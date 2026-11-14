// SPDX-License-Identifier: GPL-2.0
/*
 * soc_accel.ko (#64): the weight buffer and register window for the GEMV accelerator.
 *
 * Binds to the device tree node "team2,soc-accel" that soc_accel.dtbo adds. The grader loads the
 * bitstream, then insmods this module and applies the overlay, and removes the module after the
 * run (PLAN.md section 5.4). The driver does three things and nothing else:
 *   - SOC_ACCEL_IOC_ALLOC: one physically contiguous buffer from CMA per open file, returning its
 *     bus address (the address the accelerator's AXI masters use).
 *   - mmap: that buffer (non-cacheable for the CPU), or the register window (device memory).
 *   - release: frees the buffer once the file and every mapping of it are gone.
 * It requests no interrupt (completion is polled, and PYNQ's generic-UIO "fabric" node already
 * holds the PL interrupt), does not claim the register region exclusively (the UIO node covers the
 * same window), and never touches the registers itself, so probing is safe with or without a
 * bitstream loaded.
 */
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/kref.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/uaccess.h>

#include "soc_accel_uapi.h"

/* The accelerator's masters see DDR low (0 to 2 GB) only: soc/vivado/build.tcl assigns them that
 * window. The board has 2 GB, and CMA (1 GB at 0x3D800000) lies inside it. */
#define SOC_ACCEL_PL_WINDOW (2ULL << 30)
#define SOC_ACCEL_MAX_ALLOC (1ULL << 30)
/* No kernel mapping: nothing in the kernel touches the buffer, so there is no need to map up to
 * 1 GB into vmalloc space. The buffer is not zeroed; the HAL fills all of it. */
#define SOC_ACCEL_DMA_ATTRS DMA_ATTR_NO_KERNEL_MAPPING

struct soc_accel {
	struct kref ref;          /* the platform device and every open file */
	struct device *dev;       /* held with get_device() until the last reference */
	struct miscdevice misc;
	struct mutex lock;        /* in_use */
	bool in_use;              /* one open file at a time */
	resource_size_t reg_base;
	resource_size_t reg_size;
};

struct soc_accel_file {
	struct soc_accel *sa;
	struct mutex lock;        /* the buffer fields */
	void *cookie;             /* from dma_alloc_attrs(); NULL until SOC_ACCEL_IOC_ALLOC */
	dma_addr_t dma;
	size_t size;
};

static void soc_accel_free_state(struct kref *ref)
{
	struct soc_accel *sa = container_of(ref, struct soc_accel, ref);

	put_device(sa->dev);
	kfree(sa);
}

static int soc_accel_open(struct inode *inode, struct file *f)
{
	/* misc_open() holds misc_mtx around this call, and remove() deregisters under the same
	 * mutex first, so the device cannot go away while we take our reference. */
	struct soc_accel *sa = container_of(f->private_data, struct soc_accel, misc);
	struct soc_accel_file *sf;

	sf = kzalloc(sizeof(*sf), GFP_KERNEL);
	if (!sf)
		return -ENOMEM;
	mutex_lock(&sa->lock);
	if (sa->in_use) {
		mutex_unlock(&sa->lock);
		kfree(sf);
		return -EBUSY;
	}
	sa->in_use = true;
	kref_get(&sa->ref);
	mutex_unlock(&sa->lock);

	mutex_init(&sf->lock);
	sf->sa = sa;
	f->private_data = sf;
	return 0;
}

/* Called when the last reference to the file goes, which includes every mmap() of it, so the
 * buffer is no longer mapped anywhere when it is freed. */
static int soc_accel_release(struct inode *inode, struct file *f)
{
	struct soc_accel_file *sf = f->private_data;
	struct soc_accel *sa = sf->sa;

	if (sf->cookie) {
		dma_free_attrs(sa->dev, sf->size, sf->cookie, sf->dma, SOC_ACCEL_DMA_ATTRS);
		dev_info(sa->dev, "freed %zu MiB at %pad\n", sf->size >> 20, &sf->dma);
	}
	mutex_lock(&sa->lock);
	sa->in_use = false;
	mutex_unlock(&sa->lock);
	kfree(sf);
	kref_put(&sa->ref, soc_accel_free_state);
	return 0;
}

static long soc_accel_alloc(struct soc_accel_file *sf, void __user *arg)
{
	struct soc_accel *sa = sf->sa;
	struct soc_accel_alloc req;
	long ret = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (!req.size || req.size > SOC_ACCEL_MAX_ALLOC)
		return -EINVAL;

	mutex_lock(&sf->lock);
	if (sf->cookie) {
		ret = -EEXIST;
		goto out;
	}
	sf->size = PAGE_ALIGN(req.size);
	sf->cookie = dma_alloc_attrs(sa->dev, sf->size, &sf->dma, GFP_KERNEL | __GFP_NOWARN,
					SOC_ACCEL_DMA_ATTRS);
	if (!sf->cookie) {
		dev_warn(sa->dev, "no contiguous %zu MiB buffer available\n", sf->size >> 20);
		ret = -ENOMEM;
		goto out;
	}
	if ((u64)sf->dma + sf->size > SOC_ACCEL_PL_WINDOW) {
		dev_warn(sa->dev, "buffer at %pad is outside the PL masters' 2 GB window\n", &sf->dma);
		dma_free_attrs(sa->dev, sf->size, sf->cookie, sf->dma, SOC_ACCEL_DMA_ATTRS);
		sf->cookie = NULL;
		ret = -ENOMEM;
		goto out;
	}
	dev_info(sa->dev, "allocated %zu MiB at %pad\n", sf->size >> 20, &sf->dma);

	req.size = sf->size;
	req.dma_addr = sf->dma;
	if (copy_to_user(arg, &req, sizeof(req)))
		ret = -EFAULT;  /* the buffer stays allocated and is freed on release */
out:
	mutex_unlock(&sf->lock);
	return ret;
}

static long soc_accel_ioctl(struct file *f, unsigned int cmd, unsigned long arg)
{
	struct soc_accel_file *sf = f->private_data;
	struct soc_accel *sa = sf->sa;

	switch (cmd) {
	case SOC_ACCEL_IOC_INFO: {
		struct soc_accel_info info = {
			.version   = SOC_ACCEL_UAPI_VERSION,
			.reg_base  = sa->reg_base,
			.reg_size  = sa->reg_size,
			.max_alloc = SOC_ACCEL_MAX_ALLOC,
		};

		return copy_to_user((void __user *)arg, &info, sizeof(info)) ? -EFAULT : 0;
	}
	case SOC_ACCEL_IOC_ALLOC:
		return soc_accel_alloc(sf, (void __user *)arg);
	default:
		return -ENOTTY;
	}
}

static int soc_accel_mmap(struct file *f, struct vm_area_struct *vma)
{
	struct soc_accel_file *sf = f->private_data;
	struct soc_accel *sa = sf->sa;
	unsigned long len = vma->vm_end - vma->vm_start;
	int ret;

	if (vma->vm_pgoff == (SOC_ACCEL_MMAP_REGS >> PAGE_SHIFT)) {
		if (len > PAGE_ALIGN(sa->reg_size))
			return -EINVAL;
		vma->vm_page_prot = pgprot_device(vma->vm_page_prot);
		vma->vm_flags |= VM_IO | VM_DONTEXPAND | VM_DONTDUMP;
		return remap_pfn_range(vma, vma->vm_start, sa->reg_base >> PAGE_SHIFT, len,
					vma->vm_page_prot);
	}

	mutex_lock(&sf->lock);
	if (!sf->cookie) {
		ret = -ENXIO;
	} else {
		/* dma_mmap_attrs() checks vm_pgoff and the length against the buffer, and maps it
		 * with the same non-cacheable attributes the device uses. */
		vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP;
		ret = dma_mmap_attrs(sa->dev, vma, sf->cookie, sf->dma, sf->size, SOC_ACCEL_DMA_ATTRS);
	}
	mutex_unlock(&sf->lock);
	return ret;
}

static const struct file_operations soc_accel_fops = {
	.owner          = THIS_MODULE,   /* rmmod is refused while the device is open */
	.open           = soc_accel_open,
	.release        = soc_accel_release,
	.unlocked_ioctl = soc_accel_ioctl,
	.mmap           = soc_accel_mmap,
};

static int soc_accel_probe(struct platform_device *pdev)
{
	struct resource *r = platform_get_resource(pdev, IORESOURCE_MEM, 0);
	struct soc_accel *sa;
	int ret;

	if (!r)
		return -ENODEV;
	ret = dma_set_mask_and_coherent(&pdev->dev, DMA_BIT_MASK(32));
	if (ret)
		return ret;

	sa = kzalloc(sizeof(*sa), GFP_KERNEL);
	if (!sa)
		return -ENOMEM;
	kref_init(&sa->ref);
	mutex_init(&sa->lock);
	sa->dev = get_device(&pdev->dev);
	sa->reg_base = r->start;
	sa->reg_size = resource_size(r);
	sa->misc.minor  = MISC_DYNAMIC_MINOR;
	sa->misc.name   = "soc_accel";
	sa->misc.fops   = &soc_accel_fops;
	sa->misc.parent = &pdev->dev;
	sa->misc.mode   = 0600;

	ret = misc_register(&sa->misc);
	if (ret) {
		put_device(sa->dev);
		kfree(sa);
		return ret;
	}
	platform_set_drvdata(pdev, sa);
	dev_info(&pdev->dev, "registers %pa, %pa bytes; /dev/soc_accel\n", &sa->reg_base, &sa->reg_size);
	return 0;
}

/* On rmmod (the module cannot go while the device is open) or when the overlay is removed (which
 * can happen while it is open: the open file keeps the state and the device alive until release). */
static int soc_accel_remove(struct platform_device *pdev)
{
	struct soc_accel *sa = platform_get_drvdata(pdev);

	misc_deregister(&sa->misc);
	dev_info(&pdev->dev, "removed\n");
	kref_put(&sa->ref, soc_accel_free_state);
	return 0;
}

static const struct of_device_id soc_accel_of_match[] = {
	{ .compatible = "team2,soc-accel" },
	{ }
};
MODULE_DEVICE_TABLE(of, soc_accel_of_match);

static struct platform_driver soc_accel_driver = {
	.probe  = soc_accel_probe,
	.remove = soc_accel_remove,
	.driver = {
		.name           = "soc_accel",
		.of_match_table = soc_accel_of_match,
	},
};
module_platform_driver(soc_accel_driver);

MODULE_DESCRIPTION("ECE382M Team 2 GEMV accelerator: CMA weight buffer and register window");
MODULE_LICENSE("GPL");
