/* gpuemu — test : énumération des GPU via libdrm (drmGetDevices2), comme Mesa,
 * le chargeur Vulkan ou nvtop. Compilation : cc drm_list.c $(pkg-config --cflags --libs libdrm)
 */
#include <stdio.h>
#include <xf86drm.h>

int main(void) {
  drmDevicePtr devs[64];
  int n = drmGetDevices2(0, devs, 64);
  if (n < 0) {
    fprintf(stderr, "drmGetDevices2: %d\n", n);
    return 1;
  }
  for (int i = 0; i < n; i++) {
    drmDevicePtr d = devs[i];
    if (d->bustype != DRM_BUS_PCI) continue;
    printf("%04x:%02x:%02x.%x %04x:%04x rev %02x sub %04x:%04x", d->businfo.pci->domain, d->businfo.pci->bus,
           d->businfo.pci->dev, d->businfo.pci->func, d->deviceinfo.pci->vendor_id, d->deviceinfo.pci->device_id,
           d->deviceinfo.pci->revision_id, d->deviceinfo.pci->subvendor_id, d->deviceinfo.pci->subdevice_id);
    for (int k = 0; k < DRM_NODE_MAX; k++)
      if (d->available_nodes & (1 << k)) printf(" %s", d->nodes[k]);
    printf("\n");
  }
  drmFreeDevices(devs, n);
  return 0;
}
