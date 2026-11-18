// SPDX-License-Identifier: GPL-2.0
/*
 * soc_accel.ko (#64): the weight buffers and register window for the GEMV accelerator.
 *
 * Binds to the device tree node "team2,soc-accel" that soc_accel.dtbo adds. The grader loads the
 * bitstream, then insmods this module and applies the overlay, and removes the module after the
 * run (PLAN.md section 5.4). The driver does four things and nothing else:
 *   - SOC_ACCEL_IOC_ALLOC: up to SOC_ACCEL_MAX_BUFFERS physically contiguous buffers from CMA per
 *     open file, each returning its bus address (the address the accelerator's AXI masters use) and
 *     its mmap offset. Several moderate buffers rather than one large one: CMA fragments over a
 *     board's uptime, and GEMV rows are independent, so the HAL splits matrices across buffers.
 *   - mmap: one of those buffers (non-cacheable for the CPU, or write-back cacheable if allocated
 *     with SOC_ACCEL_ALLOC_CACHEABLE), or the register window (device memory).
 *   - release: frees every buffer once the file and every mapping of it are gone, but never while
 *     the accelerator may still be using them (below).
 *   - remove: the same, with a bounded wait.
 * It requests no interrupt (completion is polled, and PYNQ's generic-UIO "fabric" node already
 * holds the PL interrupt) and does not claim the register region exclusively (the UIO node covers
 * the same window).
 *
 * Buffers and a running job (soc/docs/INTERFACE.md section 7). If the process dies mid-job (for
 * example SIGKILL), the kernel closes the device while the accelerator may still read weights and
 * write results. Freeing the buffers then would hand memory the IP is writing to someone else. So
 * on release, if the process mapped the register window (the only way it could start a job), the
 * driver reads AP_CTRL and, while the IP is busy, keeps the buffers on a pending list and frees
 * them once it is idle. A file that never mapped the registers cannot have started a job, so its
 * buffers are freed at once and the driver never touches the hardware: probing and plain buffer
 * use stay safe with no bitstream loaded. On remove, pending buffers get up to 2 s; if the IP is
 * still busy then, they are deliberately left allocated (with a warning): leaking them until a
 * reboot is safer than corrupting memory. Only reloading the bitstream resets a stuck IP.
 */
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/jiffies.h>
#include <linux/kref.h>
#include <linux/list.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include <linux/workqueue.h>

#include "soc_accel_uapi.h"

/* The accelerator's masters see DDR low (0 to 2 GB) only: soc/vivado/build.tcl assigns them that
 * window. The board has 2 GB, and CMA (1 GB at 0x3D800000) lies inside it. */
#define SOC_ACCEL_PL_WINDOW (2ULL << 30)
#define SOC_ACCEL_MAX_ALLOC (256ULL << 20)
/* No kernel mapping: nothing in the kernel touches the buffer, so there is no need to map up to
 * 1 GB into vmalloc space. The buffer is not zeroed; the HAL fills all of it. */
#define SOC_ACCEL_DMA_ATTRS DMA_ATTR_NO_KERNEL_MAPPING

/* AP_CTRL (soc/docs/INTERFACE.md section 2): bit 0 ap_start, bit 2 ap_idle. The IP is idle with no
 * job queued when (AP_CTRL & (AP_START | AP_IDLE)) == AP_IDLE. Reading clears ap_done (bit 1),
 * which completion does not use. */
#define SOC_ACCEL_AP_CTRL  0x00
#define SOC_ACCEL_AP_START BIT(0)
#define SOC_ACCEL_AP_IDLE  BIT(2)
#define SOC_ACCEL_REMOVE_WAIT_MS 2000   /* above the timeout of the largest job of either model */

/* Test hook: make the IP look busy for this long after a release that read AP_CTRL, so the
 * deferred-free and remove paths can be exercised with an IP whose jobs finish in nanoseconds. */
static unsigned int fake_busy_ms;
module_param(fake_busy_ms, uint, 0644);
MODULE_PARM_DESC(fake_busy_ms, "test only: report the IP busy for this many ms after a close (default 0)");

struct soc_accel_buf {
	void *cookie;             /* from dma_alloc_attrs() */
	dma_addr_t dma;
	size_t size;
	bool cacheable;           /* SOC_ACCEL_ALLOC_CACHEABLE */
};

/* Buffers of a closed file, kept until the IP is idle. */
struct soc_accel_pending {
	struct list_head node;
	unsigned long since;      /* jiffies at release */
	unsigned int n_bufs;
	struct soc_accel_buf bufs[];
};

struct soc_accel {
	struct kref ref;          /* the platform device, every open file and every pending entry */
	struct device *dev;       /* held with get_device() until the last reference */
	struct miscdevice misc;
	void __iomem *regs;       /* mapped at probe, read only to check AP_CTRL (see above) */
	struct mutex lock;        /* in_use, removing, pending, fake_until */
	bool in_use;              /* one open file at a time */
	bool removing;            /* remove() has run: no more deferred work */
	struct list_head pending;
	struct delayed_work reap;
	unsigned long fake_until; /* jiffies; test hook */
	resource_size_t reg_base;
	resource_size_t reg_size;
};

struct soc_accel_file {
	struct soc_accel *sa;
	struct mutex lock;        /* n_bufs, bufs and regs_mapped */
	bool regs_mapped;         /* the process could have started a job */
	unsigned int n_bufs;
	struct soc_accel_buf bufs[SOC_ACCEL_MAX_BUFFERS];
};

static void soc_accel_free_state(struct kref *ref)
{
	struct soc_accel *sa = container_of(ref, struct soc_accel, ref);

	iounmap(sa->regs);
	put_device(sa->dev);
	kfree(sa);
}

/* Call with sa->lock held. */
static bool soc_accel_ip_idle(struct soc_accel *sa)
{
	if (time_before(jiffies, sa->fake_until))
		return false;
	return (readl(sa->regs + SOC_ACCEL_AP_CTRL) & (SOC_ACCEL_AP_START | SOC_ACCEL_AP_IDLE)) ==
		SOC_ACCEL_AP_IDLE;
}

static size_t soc_accel_free_bufs(struct soc_accel *sa, struct soc_accel_buf *bufs, unsigned int n)
{
	size_t total = 0;
	unsigned int i;

	for (i = 0; i < n; i++) {
		dma_free_attrs(sa->dev, bufs[i].size, bufs[i].cookie, bufs[i].dma, SOC_ACCEL_DMA_ATTRS);
		total += bufs[i].size;
	}
	return total;
}

/* Free or leak every pending entry. Call with sa->lock held. */
static void soc_accel_drain_pending(struct soc_accel *sa, bool leak)
{
	struct soc_accel_pending *p, *tmp;

	list_for_each_entry_safe(p, tmp, &sa->pending, node) {
		if (leak) {
			size_t total = 0;
			unsigned int i;

			for (i = 0; i < p->n_bufs; i++)
				total += p->bufs[i].size;
			dev_warn(sa->dev, "IP still busy: leaving %u buffers, %zu MiB, allocated until a reboot\n",
					p->n_bufs, total >> 20);
		} else {
			size_t total = soc_accel_free_bufs(sa, p->bufs, p->n_bufs);

			dev_info(sa->dev, "IP idle after %u ms: freed %u buffers, %zu MiB\n",
					jiffies_to_msecs(jiffies - p->since), p->n_bufs, total >> 20);
		}
		list_del(&p->node);
		kfree(p);
		kref_put(&sa->ref, soc_accel_free_state);  /* sa stays: the caller holds a reference */
	}
}

static void soc_accel_reap(struct work_struct *w)
{
	struct soc_accel *sa = container_of(to_delayed_work(w), struct soc_accel, reap);
	struct soc_accel_pending *first;
	bool again;

	mutex_lock(&sa->lock);
	if (!sa->removing && !list_empty(&sa->pending) && soc_accel_ip_idle(sa))
		soc_accel_drain_pending(sa, false);
	again = !sa->removing && !list_empty(&sa->pending);
	if (again) {
		/* Poll every 10 ms for the first second, then every 100 ms. */
		first = list_first_entry(&sa->pending, struct soc_accel_pending, node);
		schedule_delayed_work(&sa->reap, msecs_to_jiffies(
			time_before(jiffies, first->since + HZ) ? 10 : 100));
	}
	mutex_unlock(&sa->lock);
}

/* Wait up to SOC_ACCEL_REMOVE_WAIT_MS for the IP, then free the pending buffers, or leak them if it
 * is still busy. Call with sa->lock held; drops and retakes it while sleeping. */
static void soc_accel_settle(struct soc_accel *sa)
{
	unsigned long deadline = jiffies + msecs_to_jiffies(SOC_ACCEL_REMOVE_WAIT_MS);
	bool idle;

	while (!list_empty(&sa->pending) && !(idle = soc_accel_ip_idle(sa)) &&
		time_before(jiffies, deadline)) {
		mutex_unlock(&sa->lock);
		msleep(10);
		mutex_lock(&sa->lock);
	}
	if (!list_empty(&sa->pending))
		soc_accel_drain_pending(sa, !soc_accel_ip_idle(sa));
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

/* Called when the last reference to the file goes, which includes every mmap() of it, so no
 * process maps the buffers any more. The IP still might (see the top of this file). */
static int soc_accel_release(struct inode *inode, struct file *f)
{
	struct soc_accel_file *sf = f->private_data;
	struct soc_accel *sa = sf->sa;
	struct soc_accel_pending *p = NULL;
	bool leak = false;
	size_t total;

	mutex_lock(&sa->lock);
	if (sf->n_bufs && sf->regs_mapped) {
		if (fake_busy_ms)
			sa->fake_until = jiffies + msecs_to_jiffies(fake_busy_ms);
		if (!soc_accel_ip_idle(sa)) {
			p = kmalloc(struct_size(p, bufs, sf->n_bufs), GFP_KERNEL);
			if (!p) {
				/* No memory for the bookkeeping: wait for the IP here instead, with
				 * the same rule as remove(): up to 2 s, then leak rather than free
				 * memory a running job may still write. */
				unsigned long deadline = jiffies + msecs_to_jiffies(SOC_ACCEL_REMOVE_WAIT_MS);

				while (!soc_accel_ip_idle(sa) && time_before(jiffies, deadline)) {
					mutex_unlock(&sa->lock);
					msleep(10);
					mutex_lock(&sa->lock);
				}
				leak = !soc_accel_ip_idle(sa);
			}
		}
	}
	if (p) {
		p->since = jiffies;
		p->n_bufs = sf->n_bufs;
		memcpy(p->bufs, sf->bufs, sf->n_bufs * sizeof(sf->bufs[0]));
		kref_get(&sa->ref);
		list_add_tail(&p->node, &sa->pending);
		dev_warn(sa->dev, "IP busy at close: keeping %u buffers until it is idle\n", p->n_bufs);
		if (sa->removing)
			soc_accel_settle(sa);   /* the device is gone: no deferred work, wait here */
		else
			schedule_delayed_work(&sa->reap, msecs_to_jiffies(10));
	} else if (leak) {
		dev_warn(sa->dev, "IP still busy: leaving %u buffers allocated until a reboot\n", sf->n_bufs);
	} else if (sf->n_bufs) {
		total = soc_accel_free_bufs(sa, sf->bufs, sf->n_bufs);
		dev_info(sa->dev, "freed %u buffers, %zu MiB\n", sf->n_bufs, total >> 20);
	}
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
	if (!req.size || req.size > SOC_ACCEL_MAX_ALLOC || (req.flags & ~SOC_ACCEL_ALLOC_CACHEABLE))
		return -EINVAL;

	mutex_lock(&sf->lock);
	if (sf->n_bufs == SOC_ACCEL_MAX_BUFFERS) {
		ret = -ENOSPC;
		goto out;
	}
	b = &sf->bufs[sf->n_bufs];
	b->size = PAGE_ALIGN(req.size);
	b->cacheable = req.flags & SOC_ACCEL_ALLOC_CACHEABLE;
	/* The cacheable mmap maps the allocated pages directly, which needs dma-direct: there the
	 * DMA_ATTR_NO_KERNEL_MAPPING cookie is the first struct page. Behind an IOMMU it is not. */
	if (b->cacheable && device_iommu_mapped(sa->dev)) {
		ret = -EOPNOTSUPP;
		goto out;
	}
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
		ret = remap_pfn_range(vma, vma->vm_start, sa->reg_base >> PAGE_SHIFT, len,
					vma->vm_page_prot);
		if (ret)
			return ret;
		/* Only once the process really has the registers: from now on release checks the IP
		 * before freeing. A failed mapping leaves the flag clear, so release reads nothing. */
		mutex_lock(&sf->lock);
		sf->regs_mapped = true;
		mutex_unlock(&sf->lock);
		return 0;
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
			if (b->cacheable)
				/* The vma's default attributes are write-back cacheable, like the kernel's
				 * linear map of these CMA pages, so no alias has mismatched attributes.
				 * vm_iomap_memory() checks vm_pgoff and the length against the buffer. */
				ret = vm_iomap_memory(vma, page_to_phys((struct page *)b->cookie), b->size);
			else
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
	/* ioremap() only maps the window, it does not access it; nothing reads it until a process that
	 * mapped the registers closes the device. Not devm_ioremap_resource(): that would claim the
	 * region, which PYNQ's UIO node shares. */
	sa->regs = ioremap(r->start, resource_size(r));
	if (!sa->regs) {
		kfree(sa);
		return -ENOMEM;
	}
	kref_init(&sa->ref);
	mutex_init(&sa->lock);
	INIT_LIST_HEAD(&sa->pending);
	INIT_DELAYED_WORK(&sa->reap, soc_accel_reap);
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
		iounmap(sa->regs);
		put_device(sa->dev);
		kfree(sa);
		return ret;
	}
	platform_set_drvdata(pdev, sa);
	dev_info(&pdev->dev, "registers %pa, %pa bytes; /dev/soc_accel\n", &sa->reg_base, &sa->reg_size);
	return 0;
}

/* On rmmod (the module cannot go while the device is open) or when the overlay is removed (which
 * can happen while it is open: the open file keeps the state and the device alive until release).
 * After this returns no deferred work runs, so the module's code can be unloaded. */
static int soc_accel_remove(struct platform_device *pdev)
{
	struct soc_accel *sa = platform_get_drvdata(pdev);

	misc_deregister(&sa->misc);
	mutex_lock(&sa->lock);
	sa->removing = true;
	mutex_unlock(&sa->lock);
	cancel_delayed_work_sync(&sa->reap);
	mutex_lock(&sa->lock);
	soc_accel_settle(sa);
	mutex_unlock(&sa->lock);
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

MODULE_DESCRIPTION("ECE382M Team 2 GEMV accelerator: CMA weight buffers and register window");
MODULE_LICENSE("GPL");
