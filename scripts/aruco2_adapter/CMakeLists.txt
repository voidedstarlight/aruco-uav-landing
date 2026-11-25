cmake_minimum_required(VERSION 3.18)
project(aruco2_adapter LANGUAGES CXX)

# Build against the same native OpenCV as the Pi bench adapter. Python cv2
# can use a different build because the binding exchanges only NumPy arrays.
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d flann objdetect)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)
set(ARUCO2_SOURCE_DIR "" CACHE PATH "Checkout of rmsalinas/aruco2")
if(NOT EXISTS "${ARUCO2_SOURCE_DIR}/src/aruco2.cpp")
    message(FATAL_ERROR "Set ARUCO2_SOURCE_DIR to the upstream ArUco2 checkout")
endif()

set(kernel "${CMAKE_CURRENT_BINARY_DIR}/opencl_kernels_aruco2")
add_custom_command(
    OUTPUT "${kernel}.cpp" "${kernel}.hpp"
    COMMAND "${CMAKE_COMMAND}" "-DCL_PATH=${ARUCO2_SOURCE_DIR}/opencl/aruco2detect.cl"
            "-DHPP_PATH=${kernel}.hpp" "-DCPP_PATH=${kernel}.cpp"
            -P "${ARUCO2_SOURCE_DIR}/utils/cl2cpp.cmake"
    DEPENDS "${ARUCO2_SOURCE_DIR}/opencl/aruco2detect.cl" "${ARUCO2_SOURCE_DIR}/utils/cl2cpp.cmake"
    VERBATIM)
pybind11_add_module(aruco2_bench ../aruco2_bench.cpp
    "${ARUCO2_SOURCE_DIR}/src/aruco2.cpp" "${ARUCO2_SOURCE_DIR}/src/aruco_dictionary.cpp"
    "${ARUCO2_SOURCE_DIR}/src/aruco2_fractal.cpp" "${kernel}.cpp")
target_compile_features(aruco2_bench PRIVATE cxx_std_17)
target_include_directories(aruco2_bench PRIVATE "${ARUCO2_SOURCE_DIR}"
    "${ARUCO2_SOURCE_DIR}/opencv2/objdetect" "${CMAKE_CURRENT_BINARY_DIR}" ${OpenCV_INCLUDE_DIRS})
target_link_libraries(aruco2_bench PRIVATE ${OpenCV_LIBS})
install(TARGETS aruco2_bench LIBRARY DESTINATION .)
