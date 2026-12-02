# NVML émulée (libnvidia-ml.so.1) et nvidia-smi émulé.

# --- libnvidia-ml.so.1 ------------------------------------------------------
add_library(gpuemu_nvml SHARED
  nvml_model.cpp
  nvml_api.cpp
  nvml_stubs.cpp)
target_include_directories(gpuemu_nvml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(gpuemu_nvml PRIVATE gpuemu_core Threads::Threads)
# Produit libnvidia-ml.so.1 (SONAME identique au vrai pilote) + lien libnvidia-ml.so
set_target_properties(gpuemu_nvml PROPERTIES
  OUTPUT_NAME nvidia-ml
  SOVERSION 1)
# Seuls les symboles nvml* (GPUEMU_EXPORT) sont exportés : rien ne fuit de gpuemu_core
# ni des instanciations de modèles de la bibliothèque standard.
target_link_options(gpuemu_nvml PRIVATE -Wl,--exclude-libs,ALL
  -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/nvml.map)
set_property(TARGET gpuemu_nvml APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/nvml.map)
gpuemu_stage_library(gpuemu_nvml ${GPUEMU_STAGE_NVIDIA})

# --- nvidia-smi ---------------------------------------------------------------
add_executable(nvidia-smi
  smi_main.cpp
  smi_util.cpp
  smi_table.cpp
  smi_query.cpp
  smi_details.cpp)
set_target_properties(nvidia-smi PROPERTIES OUTPUT_NAME nvidia-smi)
# Lien direct sur NOTRE libnvidia-ml : toutes les valeurs affichées passent par NVML.
target_link_libraries(nvidia-smi PRIVATE gpuemu_nvml)
# RUNPATH relatif : bin/../nvidia (fonctionne dans le stage comme une fois installé)
set_target_properties(nvidia-smi PROPERTIES
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "$ORIGIN/../nvidia")
gpuemu_stage_tool(nvidia-smi ${GPUEMU_STAGE_TOOLS})
