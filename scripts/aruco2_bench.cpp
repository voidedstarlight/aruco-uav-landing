// Python adapter for the upstream rmsalinas/aruco2 detector.
// Only image bytes, marker IDs and pixel coordinates cross the OpenCV ABI boundary.
#include <opencv2/objdetect/aruco2.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

py::tuple detect_markers(py::array_t<unsigned char, py::array::c_style> image,
                         double error_correction_rate, double max_erroneous_bits_in_border_rate) {
    if (image.ndim() != 2)
        throw py::value_error("Expected a contiguous grayscale image");
    cv::Mat gray(image.shape(0), image.shape(1), CV_8UC1, image.mutable_data());
    cv::aruco2::DetectionParameters params;
    params.errorCorrectionRate = error_correction_rate;
    params.maxErroneousBitsInBorderRate = max_erroneous_bits_in_border_rate;
    std::vector<cv::aruco2::FiducialMarker> markers;
    {
        // Keep the ROS executor runnable while the camera worker is in native code.
        py::gil_scoped_release release;
        markers = cv::aruco2::detectFiducialMarkers(gray, cv::aruco2::DICT_4X4_50, params);
    }
    py::list corners;
    if (markers.empty())
        return py::make_tuple(corners, py::none(), py::list());

    py::array_t<int> ids({static_cast<int>(markers.size()), 1});
    auto id = ids.mutable_unchecked<2>();
    for (size_t i = 0; i < markers.size(); ++i) {
        id(i, 0) = markers[i].id;
        py::array_t<float> points({1, 4, 2});
        auto xy = points.mutable_unchecked<3>();
        for (int j = 0; j < 4; ++j) {
            const auto &point = markers[i].corners.at(j);
            xy(0, j, 0) = point.x;
            xy(0, j, 1) = point.y;
        }
        corners.append(points);
    }
    return py::make_tuple(corners, ids, py::list());
}

PYBIND11_MODULE(aruco2_bench, m) {
    const cv::aruco2::DetectionParameters defaults;
    m.def("detectMarkers", &detect_markers, py::arg("image").noconvert(),
          py::arg("errorCorrectionRate") = defaults.errorCorrectionRate,
          py::arg("maxErroneousBitsInBorderRate") = defaults.maxErroneousBitsInBorderRate);
    m.def("set_threads", &cv::setNumThreads);
}
