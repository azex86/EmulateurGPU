# gpuemu — couche Vulkan au-dessus de lavapipe
#
# Produit dans le stage :
#   lib/gpuemu/libgpuemu_vulkan_layer.so                     la couche VK_LAYER_GPUEMU_emulation
#   share/gpuemu/vulkan/implicit_layer.d/gpuemu_layer.json   son manifeste (couche implicite,
#                                                            chemin de bibliothèque relatif)
#   share/gpuemu/vulkan/icd.d/gpuemu_lvp_NN.json             manifestes ICD lavapipe (NN = 00..63)
#
# Pourquoi plusieurs manifestes ICD identiques : le chargeur Vulkan crée un VkPhysicalDevice
# par pilote chargé. Lister N manifestes DISTINCTS (le chargeur fusionne les chemins
# identiques) donne N appareils lavapipe réels et indépendants, un par GPU émulé, sans
# avoir à envelopper les handles. La session émulée positionne :
#   VK_ADD_IMPLICIT_LAYER_PATH = <stage>/share/gpuemu/vulkan/implicit_layer.d
#   VK_ADD_DRIVER_FILES        = gpuemu_lvp_00.json:...:gpuemu_lvp_<N-1>.json (chemins complets)
#   VK_LOADER_DRIVERS_SELECT   = *gpuemu_lvp_*   (écarte les vrais pilotes : radv, anv...)
# VK_DRIVER_FILES / VK_ICD_FILENAMES ne doivent PAS être utilisés : ncnn (simplevk) lit
# ces variables et, si elles désignent un seul manifeste, charge directement le pilote
# en contournant le chargeur Vulkan... et donc la couche.

find_path(GPUEMU_VULKAN_INCLUDE_DIR vulkan/vk_layer.h)
if(NOT GPUEMU_VULKAN_INCLUDE_DIR)
  message(WARNING "gpuemu : en-têtes Vulkan introuvables (paquet libvulkan-dev) : couche Vulkan non construite")
  return()
endif()

set(GPUEMU_VULKAN_MAX_GPUS 64 CACHE STRING "Nombre de manifestes ICD lavapipe générés (GPU émulés visibles en Vulkan)")

# --- Bibliothèque de la couche -----------------------------------------------------------
add_library(gpuemu_vulkan_layer SHARED
  layer.cpp
  vk_identity.cpp)
set_target_properties(gpuemu_vulkan_layer PROPERTIES OUTPUT_NAME gpuemu_vulkan_layer)
target_include_directories(gpuemu_vulkan_layer PRIVATE ${GPUEMU_VULKAN_INCLUDE_DIR})
target_link_libraries(gpuemu_vulkan_layer PRIVATE gpuemu_core Threads::Threads)
# La couche est chargée dans n'importe quel processus Vulkan (Python, applications avec leur
# propre libstdc++...) : libstdc++/libgcc liées statiquement et masquées, seuls les points
# d'entrée de la couche sont exportés. Pas de lien vers libvulkan (interdit pour une couche).
target_link_options(gpuemu_vulkan_layer PRIVATE
  -static-libstdc++ -static-libgcc
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/layer.map
  -Wl,-z,nodelete)
set_property(TARGET gpuemu_vulkan_layer APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/layer.map)
gpuemu_stage_library(gpuemu_vulkan_layer ${GPUEMU_STAGE_LIB})

# --- Manifeste de la couche ----------------------------------------------------------------
# api_version : version des en-têtes Vulkan utilisés pour compiler la couche.
file(STRINGS ${GPUEMU_VULKAN_INCLUDE_DIR}/vulkan/vulkan_core.h _ge_vkhv REGEX "^#define VK_HEADER_VERSION [0-9]+")
string(REGEX REPLACE ".* ([0-9]+)$" "\\1" _ge_vkhv "${_ge_vkhv}")
file(STRINGS ${GPUEMU_VULKAN_INCLUDE_DIR}/vulkan/vulkan_core.h _ge_vk14 REGEX "^#define VK_VERSION_1_4 1")
if(_ge_vk14)
  set(GPUEMU_VK_LAYER_API "1.4.${_ge_vkhv}")
else()
  set(GPUEMU_VK_LAYER_API "1.3.${_ge_vkhv}")
endif()

set(GPUEMU_VK_DIR ${GPUEMU_STAGE_SHARE}/vulkan)
file(RELATIVE_PATH GPUEMU_VK_LAYER_LIB ${GPUEMU_VK_DIR}/implicit_layer.d
     ${GPUEMU_STAGE_LIB}/libgpuemu_vulkan_layer.so)
file(CONFIGURE OUTPUT ${GPUEMU_VK_DIR}/implicit_layer.d/gpuemu_layer.json @ONLY CONTENT [=[
{
  "file_format_version": "1.2.0",
  "layer": {
    "name": "VK_LAYER_GPUEMU_emulation",
    "type": "GLOBAL",
    "library_path": "@GPUEMU_VK_LAYER_LIB@",
    "api_version": "@GPUEMU_VK_LAYER_API@",
    "implementation_version": "1",
    "description": "gpuemu : GPU NVIDIA/AMD/Intel émulés au-dessus de lavapipe",
    "functions": {
      "vkNegotiateLoaderLayerInterfaceVersion": "vkNegotiateLoaderLayerInterfaceVersion"
    },
    "device_extensions": [
      { "name": "VK_EXT_pci_bus_info", "spec_version": "2" },
      { "name": "VK_EXT_physical_device_drm", "spec_version": "1" }
    ],
    "enable_environment": { "GPUEMU_ACTIVE": "1" },
    "disable_environment": { "GPUEMU_VULKAN_DISABLE": "1" }
  }
}
]=])

# --- Manifestes ICD lavapipe -----------------------------------------------------------------
# Bibliothèque et version reprises du manifeste lavapipe du système quand il existe.
set(GPUEMU_LVP_LIBRARY "libvulkan_lvp.so")
set(GPUEMU_LVP_API "1.4.0")
find_file(GPUEMU_LVP_ICD_JSON NAMES lvp_icd.json lvp_icd.x86_64.json lvp_icd.aarch64.json
          PATHS /usr/share/vulkan/icd.d /usr/local/share/vulkan/icd.d /etc/vulkan/icd.d NO_DEFAULT_PATH)
if(GPUEMU_LVP_ICD_JSON)
  file(READ ${GPUEMU_LVP_ICD_JSON} _ge_lvp)
  string(JSON _ge_lib ERROR_VARIABLE _ge_err GET "${_ge_lvp}" ICD library_path)
  if(NOT _ge_err AND _ge_lib)
    # Chemin relatif au manifeste d'origine → absolu (un nom nu reste cherché par dlopen)
    if(_ge_lib MATCHES "/" AND NOT IS_ABSOLUTE "${_ge_lib}")
      get_filename_component(_ge_dir ${GPUEMU_LVP_ICD_JSON} DIRECTORY)
      get_filename_component(_ge_lib "${_ge_dir}/${_ge_lib}" ABSOLUTE)
    endif()
    set(GPUEMU_LVP_LIBRARY "${_ge_lib}")
  endif()
  string(JSON _ge_api ERROR_VARIABLE _ge_err GET "${_ge_lvp}" ICD api_version)
  if(NOT _ge_err AND _ge_api)
    set(GPUEMU_LVP_API "${_ge_api}")
  endif()
  message(STATUS "gpuemu : lavapipe pour la couche Vulkan : ${GPUEMU_LVP_LIBRARY} (Vulkan ${GPUEMU_LVP_API})")
else()
  message(STATUS "gpuemu : manifeste lavapipe introuvable (paquet mesa-vulkan-drivers ?) : ${GPUEMU_LVP_LIBRARY} supposé")
endif()

math(EXPR _ge_last "${GPUEMU_VULKAN_MAX_GPUS} - 1")
foreach(i RANGE ${_ge_last})
  if(i LESS 10)
    set(_ge_n "0${i}")
  else()
    set(_ge_n "${i}")
  endif()
  file(CONFIGURE OUTPUT ${GPUEMU_VK_DIR}/icd.d/gpuemu_lvp_${_ge_n}.json @ONLY CONTENT [=[
{
  "file_format_version": "1.0.1",
  "ICD": {
    "library_path": "@GPUEMU_LVP_LIBRARY@",
    "api_version": "@GPUEMU_LVP_API@"
  }
}
]=])
endforeach()
