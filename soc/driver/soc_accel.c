// SPDX-License-Identifier: GPL-2.0
/*
 * soc_accel.ko (#64): the weight buffer and register window for the GEMV accelerator.
 *
 * Binds to the device tree node "team2,soc-accel" that soc_accel.dtbo adds. The grader loads the
 * bitstream, then insmods this module and applies the overlay, and removes the module after the
 * run (PLAN.md section 5.4). The driver does three things and nothing else:
 *   - SOC_ACCEL_IOC_ALLOC: up to SOC_ACCEL_MAX_BUFFERS physically contiguous buffers from CMA per
 *     open file, each returning its bus address (the address the accelerator's AXI masters use) and
 *     its mmap offset. Several moderate buffers rather than one large one: CMA fragments over a
 *     board's uptime, and GEMV rows are independent, so the HAL splits matrices across buffers.
 *   - mmap: one of those buffers (non-cacheable for the CPU), or the register window (device memory).
 *   - release: frees every buffer once the file and every mapping of it are gone.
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
#define SOC_ACCEL_MAX_ALLOC (256ULL << 20)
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

struct soc_accel_buf {
	void *cookie;             /* from dma_alloc_attrs() */
	dma_addr_t dma;
	size_t size;
};

struct soc_accel_file {
	struct soc_accel *sa;
	struct mutex lock;        /* n_bufs and bufs */
	unsigned int n_bufs;
	struct soc_accel_buf bufs[SOC_ACCEL_MAX_BUFFERS];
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

	sf = kvzalloc(sizeof(*sf), GFP_KERNEL);
	if (!sf)
		return -ENOMEM;
	mutex_lock(&sa->lock);
	if (sa->in_use) {
		mutex_unlock(&sa->lock);
		kvfree(sf);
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
	size_t total = 0;
	unsigned int i;

	for (i = 0; i < sf->n_bufs; i++) {
		struct soc_accel_buf *b = &sf->bufs[i];

		dma_free_attrs(sa->dev, b->size, b->cookie, b->dma, SOC_ACCEL_DMA_ATTRS);
		total += b->size;
	}
	if (sf->n_bufs)
		dev_info(sa->dev, "freed %u buffers, %zu MiB\n", sf->n_bufs, total >> 20);
	mutex_lock(&sa->lock);
	sa->in_use = false;
	mutex_unlock(&sa->lock);
	kvfree(sf);
	kref_put(&sa->ref, soc_accel_free_state);
	return 0;
}

static long soc_accel_alloc(struct soc_accel_file *sf, void __user *arg)
{
	struct soc_accel *sa = sf->sa;
	struct soc_accel_alloc req;
	struct soc_accel_buf *b;
	long ret = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (!req.size || req.size > SOC_ACCEL_MAX_ALLOC)
		return -EINVAL;

	mutex_lock(&sf->lock);
	if (sf->n_bufs == SOC_ACCEL_MAX_BUFFERS) {
		ret = -ENOSPC;
		goto out;
	}
	b = &sf->bufs[sf->n_bufs];
	b->size = PAGE_ALIGN(req.size);
	/* No warning on failure: the HAL retries with smaller sizes, so a failure is expected. */
	b->cookie = dma_alloc_attrs(sa->dev, b->size, &b->dma, GFP_KERNEL | __GFP_NOWARN,
					SOC_ACCEL_DMA_ATTRS);
	if (!b->cookie) {
		dev_dbg(sa->dev, "no contiguous %zu KiB buffer available\n", b->size >> 10);
		ret = -ENOMEM;
		goto out;
	}
	if ((u64)b->dma + b->size > SOC_ACCEL_PL_WINDOW) {
		dev_warn(sa->dev, "buffer at %pad is outside the PL masters' 2 GB window\n", &b->dma);
		dma_free_attrs(sa->dev, b->size, b->cookie, b->dma, SOC_ACCEL_DMA_ATTRS);
		ret = -ENOMEM;
		goto out;
	}

	req.size = b->size;
	req.dma_addr = b->dma;
	req.index = sf->n_bufs;
	req.mmap_offset = (u64)(sf->n_bufs + 1) * SOC_ACCEL_MMAP_STRIDE;
	req.reserved = 0;
	sf->n_bufs++;   /* counted before copy_to_user, so a fault still frees it on release */
	if (copy_to_user(arg, &req, sizeof(req)))
		ret = -EFAULT;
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
			.version     = SOC_ACCEL_UAPI_VERSION,
			.max_buffers = SOC_ACCEL_MAX_BUFFERS,
			.reg_base    = sa->reg_base,
			.reg_size    = sa->reg_size,
			.max_alloc   = SOC_ACCEL_MAX_ALLOC,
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

	/* Buffer i is at offset (i + 1) * SOC_ACCEL_MMAP_STRIDE; the rest of the offset is a page
	 * offset within it. */
	{
		const unsigned long stride = SOC_ACCEL_MMAP_STRIDE >> PAGE_SHIFT;
		unsigned long slot = vma->vm_pgoff / stride;
		struct soc_accel_buf *b;

		mutex_lock(&sf->lock);
		if (slot == 0 || slot > sf->n_bufs) {
			ret = -ENXIO;
		} else {
			b = &sf->bufs[slot - 1];
			/* dma_mmap_attrs() reads vm_pgoff as the page offset into the buffer and checks it
			 * and the length against the buffer; it maps with the device's non-cacheable
			 * attributes. */
			vma->vm_pgoff -= slot * stride;
			vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP;
			ret = dma_mmap_attrs(sa->dev, vma, b->cookie, b->dma, b->size, SOC_ACCEL_DMA_ATTRS);
		}
		mutex_unlock(&sf->lock);
	}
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
