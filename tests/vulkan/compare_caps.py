#!/usr/bin/env python3
# gpuemu — vérifie la « règle essentielle » de la couche Vulkan :
# tout ce qui influence l'exécution reste identique à lavapipe.
#
# Usage : compare_caps.py <lavapipe.json> <emule.json>
#   (fichiers produits par « vulkaninfo --json=0 -o fichier », sans / avec la couche)
#
# Compare extensions, fonctionnalités, propriétés, formats et familles de files. Seules
# les différences de la liste blanche ci-dessous (identité purement informative) sont
# admises ; toute autre différence (limite, sous-groupes, extension, format...) est une erreur.
import json
import sys

# Champs maquillés autorisés à différer
ALLOWED_DIFF = {
    "/properties/VkPhysicalDeviceProperties/vendorID",
    "/properties/VkPhysicalDeviceProperties/deviceID",
    "/properties/VkPhysicalDeviceProperties/deviceType",
    "/properties/VkPhysicalDeviceProperties/driverVersion",
    "/properties/VkPhysicalDeviceProperties/deviceName",
    "/properties/VkPhysicalDeviceProperties/pipelineCacheUUID",
    "/properties/VkPhysicalDeviceVulkan11Properties/deviceUUID",
    "/properties/VkPhysicalDeviceVulkan11Properties/driverUUID",
    "/properties/VkPhysicalDeviceIDProperties/deviceUUID",
    "/properties/VkPhysicalDeviceIDProperties/driverUUID",
}
ALLOWED_PREFIX = (
    "/properties/VkPhysicalDeviceVulkan12Properties/driverID",
    "/properties/VkPhysicalDeviceVulkan12Properties/driverName",
    "/properties/VkPhysicalDeviceVulkan12Properties/driverInfo",
    "/properties/VkPhysicalDeviceVulkan12Properties/conformanceVersion",
    "/properties/VkPhysicalDeviceDriverProperties/",
)
# Ajouts autorisés : extensions purement informatives fournies par la couche
ALLOWED_ADD = {
    "/extensions/VK_EXT_pci_bus_info",
    "/extensions/VK_EXT_physical_device_drm",
    "/properties/VkPhysicalDevicePCIBusInfoPropertiesEXT",
    "/properties/VkPhysicalDeviceDrmPropertiesEXT",
}


def main():
    raw = json.load(open(sys.argv[1]))["capabilities"]["device"]
    emu = json.load(open(sys.argv[2]))["capabilities"]["device"]
    errors, allowed = [], []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                p = path + "/" + k
                if k not in a:
                    (allowed if p in ALLOWED_ADD else errors).append("ajout " + p)
                elif k not in b:
                    errors.append("retrait " + p)
                else:
                    walk(a[k], b[k], p)
        elif a != b:
            ok = path in ALLOWED_DIFF or path.startswith(ALLOWED_PREFIX)
            (allowed if ok else errors).append(f"{path} : {str(a)[:50]} → {str(b)[:50]}")

    walk(raw, emu, "")
    print(f"{len(allowed)} différence(s) d'identité admise(s), {len(errors)} différence(s) interdite(s)")
    for e in errors:
        print("  INTERDIT :", e)
    for key in ("extensions", "features", "formats", "queueFamiliesProperties"):
        print(f"  {key} : {len(raw.get(key, {}))} entrées comparées")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
