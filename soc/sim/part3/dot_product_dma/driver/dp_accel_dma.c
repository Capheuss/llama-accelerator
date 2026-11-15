// SPDX-License-Identifier: GPL-2.0
/* Interrupt-driven driver for the separate Lab 3 HP0 DMA accelerator, Linux 5.15.
 * Allocates the shared memory through the DMA API; userspace never picks a
 * physical address. The manually created platform device describes the lab's
 * direct, non-coherent HP0 path (no IOMMU translation). */
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/miscdevice.h>
#include <linux/fs.h>
#include <linux/mm.h>
#include <linux/dma-mapping.h>
#include <linux/io.h>
#include <linux/completion.h>
#include <linux/interrupt.h>
#include <linux/jiffies.h>
#include <linux/of_irq.h>
#include <linux/mutex.h>
#include <linux/uaccess.h>
#include <linux/bitops.h>
#include "../dp_accel_dma.h"

static struct platform_device *pdev;
static void __iomem *regs;
static void *buffer;
static dma_addr_t dma_address;
static DEFINE_MUTEX(job_lock);
static DECLARE_COMPLETION(job_done);
static int completion_irq;
static bool irq_mapping_owned;
static atomic_t opened = ATOMIC_INIT(0);
static bool timeout_pin;
static int probe_result = -ENODEV;
static u32 features;
/* Only descriptor registers pass through this cache. Ownership is exclusive;
 * open/release and failed jobs invalidate it, and job_lock serializes updates. */
static u32 config_values[ACCEL_REUSE_Y / 4 + 1];
static u32 config_valid;
static bool resident_valid;
static u32 resident_n;

static void invalidate_configuration(void)
{
    config_valid = 0;
    resident_valid = false;
}

static void write_config(unsigned int offset, u32 value)
{
    const unsigned int index = offset / 4;
    if (!(config_valid & BIT(index)) || config_values[index] != value) {
        writel(value, regs + offset);
        config_values[index] = value;
        config_valid |= BIT(index);
    }
}

static u32 status(void) { return readl(regs + ACCEL_STATUS); }

static void accel_mask_irq(void)
{
    writel(0, regs + ACCEL_IRQ_ENABLE);
    readl(regs + ACCEL_IRQ_ENABLE); /* Flush the mask before synchronization. */
}

static irqreturn_t accel_irq_handler(int irq, void *data)
{
    if (!(readl(regs + ACCEL_IRQ_ENABLE) && (status() & ACCEL_DONE)))
        return IRQ_NONE;
    /* Deassert the level IRQ, but preserve DONE/ERROR until RUN reads them. */
    accel_mask_irq();
    complete(&job_done);
    return IRQ_HANDLED;
}

static int accel_open(struct inode *inode, struct file *file)
{
    if (atomic_cmpxchg(&opened, 0, 1)) return -EBUSY;
    // A timed-out previous owner may have closed while DMA is still active.
    // Reject a new owner before it can map and overwrite the shared inputs.
    if (status() & ACCEL_BUSY) {
        atomic_set(&opened, 0);
        return -EBUSY;
    }
    invalidate_configuration(); // A previous owner may have used the PIO interface.
    return 0;
}

static int accel_release(struct inode *inode, struct file *file)
{
    /* VMA references also keep this file/module alive until munmap. */
    invalidate_configuration();
    atomic_set(&opened, 0);
    return 0;
}

static long accel_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct accel_dma_info info = { .dma_address = dma_address,
        .bytes = ACCEL_BUFFER_BYTES,
        .features = features };
    struct accel_dma_job job = {0};
    struct accel_dma_batch batch = {0};
    bool batching = cmd == ACCEL_DMA_BATCH;
    bool weight_stream = false;
    unsigned long completed;
    int ret = 0;
    if (cmd == ACCEL_DMA_INFO)
        return copy_to_user((void __user *)arg, &info, sizeof(info)) ? -EFAULT : 0;
    if (cmd != ACCEL_DMA_RUN && !batching) return -ENOTTY;
    if (batching) {
        if (!(info.features & ACCEL_DMA_FEAT_BATCH8)) return -EOPNOTSUPP;
        if (copy_from_user(&batch, (void __user *)arg, sizeof(batch))) return -EFAULT;
        if ((batch.reserved & ~(ACCEL_DMA_BATCH_REUSE_Y | ACCEL_DMA_BATCH_WEIGHT_STREAM)) || !batch.rows ||
            batch.rows > ACCEL_MAX_ROWS) return -EINVAL;
        if ((batch.reserved & ACCEL_DMA_BATCH_REUSE_Y) && !(features & ACCEL_DMA_FEAT_REUSE_Y)) return -EOPNOTSUPP;
        weight_stream = batch.reserved & ACCEL_DMA_BATCH_WEIGHT_STREAM;
        if (weight_stream && !(features & ACCEL_DMA_FEAT_WEIGHT_STREAM)) return -EOPNOTSUPP;
        job.n = batch.n;
    } else if (copy_from_user(&job, (void __user *)arg, sizeof(job))) return -EFAULT;
    if (job.reserved || job.n > ACCEL_MAX_ELEMENTS || job.n % ACCEL_BLOCK_SIZE)
        return -EINVAL;
    if (mutex_lock_interruptible(&job_lock)) return -ERESTARTSYS;
    if (status() & ACCEL_BUSY) { ret = -EBUSY; goto out; }
    /* A file owner can also use PIO via /dev/mem. One mode read detects that
     * transition (or device reset); capability bits occupy the upper half. */
    if (config_valid && (readl(regs + ACCEL_MODE) & 0xffffu) != config_values[ACCEL_MODE / 4])
        invalidate_configuration();
    if (batching && (batch.reserved & ACCEL_DMA_BATCH_REUSE_Y) && (!resident_valid || resident_n != job.n)) {
        ret = -ESTALE;
        goto out;
    }
    if (timeout_pin) {
        /* A later successful call can recover after a delayed completion. */
        timeout_pin = false;
        module_put(THIS_MODULE);
    }
    /* Drain an old handler before clearing its completion or starting a job. */
    accel_mask_irq();
    synchronize_irq(completion_irq);
    writel(ACCEL_ACK, regs + ACCEL_CTRL);
    reinit_completion(&job_done);
    if ((config_valid & BIT(ACCEL_MODE / 4)) &&
        config_values[ACCEL_MODE / 4] != (batching ? ACCEL_MODE_BATCH : ACCEL_MODE_DMA))
        config_valid = 0; // Force complete configuration on a DMA/BATCH mode change.
    write_config(ACCEL_MODE, batching ? ACCEL_MODE_BATCH : ACCEL_MODE_DMA);
    if (batching) {
        write_config(ACCEL_ROWS, batch.rows);
        write_config(ACCEL_X_STRIDE, weight_stream ? job.n + job.n / 16 : ACCEL_BATCH_X_STRIDE);
        write_config(ACCEL_DX_STRIDE, weight_stream ? job.n + job.n / 16 : ACCEL_BATCH_DX_STRIDE);
    }
    write_config(ACCEL_X_ADDR, lower_32_bits(dma_address + (batching ? ACCEL_BATCH_X : ACCEL_BUFFER_X)));
    write_config(ACCEL_Y_ADDR, lower_32_bits(dma_address + ACCEL_BUFFER_Y));
    write_config(ACCEL_DX_ADDR, lower_32_bits(dma_address +
                 (batching ? (weight_stream ? ACCEL_BATCH_X + job.n : ACCEL_BATCH_DX) : ACCEL_BUFFER_DX)));
    write_config(ACCEL_DY_ADDR, lower_32_bits(dma_address + ACCEL_BUFFER_DY));
    write_config(ACCEL_DST_ADDR, lower_32_bits(dma_address + (batching ? ACCEL_BATCH_OUT : ACCEL_BUFFER_OUT)));
    write_config(ACCEL_N, job.n);
    if (features & ACCEL_DMA_FEAT_REUSE_Y)
        write_config(ACCEL_REUSE_Y, batching && (batch.reserved & ACCEL_DMA_BATCH_REUSE_Y) ? 1 : 0);
    dma_wmb(); // Inputs must become visible before the device sees START.
    writel(1, regs + ACCEL_IRQ_ENABLE);
    writel(ACCEL_START, regs + ACCEL_CTRL);
    completed = wait_for_completion_timeout(&job_done, msecs_to_jiffies(5000));
    accel_mask_irq();
    synchronize_irq(completion_irq);
    /* An IRQ racing the timeout may have completed before synchronization. */
    if (!completed && !completion_done(&job_done)) {
        ret = -ETIMEDOUT;
        /* There is no hardware abort. Never free an in-flight DMA buffer.
         * Keep the module/allocation alive until a subsequent RUN sees idle,
         * or until the guest reboots. A close alone cannot revoke bus DMA. */
        if (!timeout_pin) { __module_get(THIS_MODULE); timeout_pin = true; }
        pr_err("accel_dma: timeout; allocation retained; wait for idle or reboot\n");
        goto out;
    }
    dma_rmb(); // Read device-produced data only after observing completion.
    job.error = readl(regs + ACCEL_ERROR_CODE);
    resident_valid = batching && !job.error;
    resident_n = job.n;
    if (batching) {
        unsigned int r;
        batch.error = job.error;
        memset(batch.result_bits, 0, sizeof(batch.result_bits));
        for (r = 0; r < batch.rows; ++r)
            batch.result_bits[r] = le32_to_cpu(*(__le32 *)(buffer + ACCEL_BATCH_OUT + r * 4));
    } else job.result_bits = le32_to_cpu(*(__le32 *)(buffer + ACCEL_BUFFER_OUT));
    writel(ACCEL_ACK, regs + ACCEL_CTRL);
    if (batching) {
        if (copy_to_user((void __user *)arg, &batch, sizeof(batch))) ret = -EFAULT;
    } else if (copy_to_user((void __user *)arg, &job, sizeof(job))) ret = -EFAULT;

out:
    if (ret || job.error) invalidate_configuration();
    mutex_unlock(&job_lock);
    return ret;
}

static int accel_mmap(struct file *file, struct vm_area_struct *vma)
{
    if (vma->vm_pgoff || (vma->vm_end - vma->vm_start != ACCEL_BUFFER_BYTES &&
         vma->vm_end - vma->vm_start != ACCEL_LEGACY_BUFFER_BYTES))
        return -EINVAL;
    vma->vm_flags |= VM_DONTCOPY | VM_DONTEXPAND | VM_DONTDUMP;
    return dma_mmap_coherent(&pdev->dev, vma, buffer, dma_address, ACCEL_BUFFER_BYTES);
}

static const struct file_operations fops = {
    .owner = THIS_MODULE, .open = accel_open, .release = accel_release,
    .unlocked_ioctl = accel_ioctl, .compat_ioctl = accel_ioctl,
    .mmap = accel_mmap, .llseek = no_llseek,
};
static struct miscdevice misc = {
    .minor = MISC_DYNAMIC_MINOR, .name = "accel_dma", .fops = &fops, .mode = 0600,
};

static int accel_probe(struct platform_device *device)
{
    int ret;
    u32 caps;
    struct device *dev = &device->dev;
    regs = devm_platform_ioremap_resource(device, 0);
    if (IS_ERR(regs)) { ret = PTR_ERR(regs); goto fail; }
    caps = readl(regs + ACCEL_MODE);
    features = (caps & ACCEL_MODE_CAP_BATCH8) ? ACCEL_DMA_FEAT_BATCH8 : 0;
    if (caps & ACCEL_MODE_CAP_REUSE_Y) features |= ACCEL_DMA_FEAT_REUSE_Y;
    if (caps & ACCEL_MODE_CAP_WEIGHT_STREAM) features |= ACCEL_DMA_FEAT_WEIGHT_STREAM;
    if (!dev->dma_mask) dev->dma_mask = &dev->coherent_dma_mask;
    // The course kernel has DMA32 but no narrower DMA zone. Its support check
    // rejects a 31-bit mask even though low DDR is available. Describe the
    // 32-bit port and its actual bus limit; also check the returned full span.
    dev->bus_dma_limit = ACCEL_DDR_END - 1;
    ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32));
    if (ret) goto fail;
    buffer = dma_alloc_coherent(dev, ACCEL_BUFFER_BYTES, &dma_address, GFP_KERNEL);
    if (!buffer) { ret = -ENOMEM; goto fail; }
    if ((u64)dma_address + ACCEL_BUFFER_BYTES > ACCEL_DDR_END) {
        ret = -ERANGE; goto free_buffer;
    }
    if (status() & ACCEL_BUSY) { ret = -EBUSY; goto free_buffer; }
    accel_mask_irq();
    writel(ACCEL_ACK, regs + ACCEL_CTRL);
    ret = platform_get_irq(device, 0);
    if (ret < 0) goto free_buffer;
    completion_irq = ret;
    ret = devm_request_irq(dev, completion_irq, accel_irq_handler, 0,
                           "accel_dma", device);
    if (ret) goto free_buffer;
    misc.parent = dev;
    ret = misc_register(&misc);
    if (ret) {
        devm_free_irq(dev, completion_irq, device);
        goto free_buffer;
    }
    dev_info(dev, "shared DMA buffer at %pad, %u bytes; non-coherent HP0; IRQ %d (GIC %u)\n",
             &dma_address, ACCEL_BUFFER_BYTES, completion_irq, ACCEL_GIC_SPI + 32);
    probe_result = 0;
    return 0;
free_buffer:
    dma_free_coherent(dev, ACCEL_BUFFER_BYTES, buffer, dma_address);
fail:
    probe_result = ret;
    return ret;
}
static int accel_remove(struct platform_device *device)
{
    misc_deregister(&misc);
    accel_mask_irq();
    devm_free_irq(&device->dev, completion_irq, device);
    dma_free_coherent(&device->dev, ACCEL_BUFFER_BYTES, buffer, dma_address);
    return 0;
}
static struct platform_driver driver = {
    .probe = accel_probe, .remove = accel_remove,
    .driver = { .name = "accel-dma", .suppress_bind_attrs = true },
};

static int accel_map_irq(void)
{
    struct of_phandle_args spec = { .args_count = 3,
        .args = { 0, ACCEL_GIC_SPI, IRQ_TYPE_LEVEL_HIGH } };
    struct irq_domain *domain;
    unsigned int existing, irq;

    /* Stock lab DTB: PL0 is SPI 89, so PL5 is SPI 94 / GIC hardware ID 126.
     * Linux virtual IRQ numbers are allocated dynamically, never hard-coded. */
    spec.np = of_find_compatible_node(NULL, NULL, "arm,gic-400");
    if (!spec.np) return -ENODEV;
    domain = irq_find_host(spec.np);
    if (!domain) { of_node_put(spec.np); return -EPROBE_DEFER; }
    existing = irq_find_mapping(domain, ACCEL_GIC_SPI + 32);
    irq = irq_create_of_mapping(&spec);
    of_node_put(spec.np);
    if (!irq) return -EINVAL;
    irq_mapping_owned = !existing;
    return irq;
}

static int __init accel_init(void)
{
    int ret;
    struct resource resources[] = {{
        .start = ACCEL_BASE, .end = ACCEL_BASE + ACCEL_MAP_SIZE - 1,
        .flags = IORESOURCE_MEM,
    }, {
        .flags = IORESOURCE_IRQ,
    }};
    ret = accel_map_irq();
    if (ret < 0) return ret;
    completion_irq = ret;
    resources[1].start = resources[1].end = completion_irq;
    ret = platform_driver_register(&driver);
    if (ret) goto dispose_irq;
    pdev = platform_device_register_simple("accel-dma", -1, resources,
                                          ARRAY_SIZE(resources));
    if (IS_ERR(pdev)) { ret = PTR_ERR(pdev); goto unregister; }
    if (!probe_result) return 0;
    ret = probe_result;
    platform_device_unregister(pdev);
unregister:
    platform_driver_unregister(&driver);
dispose_irq:
    if (irq_mapping_owned) irq_dispose_mapping(completion_irq);
    return ret;
}
static void __exit accel_exit(void)
{
    platform_device_unregister(pdev);
    platform_driver_unregister(&driver);
    if (irq_mapping_owned) irq_dispose_mapping(completion_irq);
}
module_init(accel_init);
module_exit(accel_exit);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Lab3 dot product DMA allocation and interrupt interface");
