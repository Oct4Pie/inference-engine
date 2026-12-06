#include "ie/model.hpp"

#ifdef IE_CUDA
#include "ie/cuda.hpp"
#endif

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstring>

namespace py = pybind11;
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

ie::View view(const Array &array) {
  return {array.data(), static_cast<std::size_t>(array.size())};
}

py::array_t<float> as_array(ie::View values, std::vector<py::ssize_t> shape) {
  py::array_t<float> result(shape);
  if (!values.empty())
    std::memcpy(result.mutable_data(), values.data(), values.size_bytes());
  return result;
}

PYBIND11_MODULE(_engine, module) {
#ifdef IE_CUDA
  module.def("_launch_rms_norm",
             [](std::uintptr_t x, std::uintptr_t w, std::uintptr_t out,
                int rows, int cols, float eps, std::uintptr_t stream) {
               ie::launch_rms_norm(reinterpret_cast<const float *>(x),
                                   reinterpret_cast<const float *>(w),
                                   reinterpret_cast<float *>(out), rows, cols,
                                   eps, reinterpret_cast<cudaStream_t>(stream));
             });
#endif
  py::class_<ie::Sequence, std::shared_ptr<ie::Sequence>>(module, "Sequence")
      .def_property_readonly("length", &ie::Sequence::length)
      .def_property_readonly("pages", &ie::Sequence::pages)
      .def_property_readonly("bytes", &ie::Sequence::bytes);
  py::class_<ie::Input>(module, "Input")
      .def(py::init<std::shared_ptr<ie::Sequence>, std::vector<int>, bool,
                    bool>(),
           py::arg("sequence"), py::arg("tokens"),
           py::arg("all_logits") = false, py::arg("logits") = true);
  py::class_<ie::Model>(module, "Model")
      .def(py::init([](const std::string &directory, const std::string &backend,
                       const std::string &format, int group, int page_size,
                       bool tiled) {
             py::gil_scoped_release release;
             return std::make_unique<ie::Model>(directory, backend,
                                                ie::parse_format(format), group,
                                                page_size, tiled);
           }),
           py::arg("directory"), py::arg("backend") = "cpu",
           py::arg("format") = "fp32", py::arg("group") = 64,
           py::arg("page_size") = 16, py::arg("tiled") = true)
      .def("sequence", &ie::Model::sequence)
      .def_property_readonly("vocab", &ie::Model::vocab)
      .def_property_readonly("eos", &ie::Model::eos)
      .def_property_readonly("context", &ie::Model::context)
      .def_property_readonly("weight_bytes", &ie::Model::weight_bytes)
      .def("step", [](ie::Model &engine, const std::vector<ie::Input> &batch) {
        std::vector<ie::Logits> logits;
        {
          py::gil_scoped_release release;
          logits = engine.step(batch);
        }
        py::list outputs;
        for (const auto &item : logits)
          outputs.append(as_array(item.data, {item.rows, engine.vocab()}));
        return outputs;
      });

  py::class_<ie::Ops>(module, "Operators")
      .def(py::init(&ie::make_ops), py::arg("backend") = "cpu")
      .def(
          "norm",
          [](ie::Ops &ops, const Array &x, const Array &weight, float epsilon) {
            return as_array(ops.norm(view(x), view(weight), epsilon),
                            {x.shape(), x.shape() + x.ndim()});
          })
      .def(
          "rope",
          [](ie::Ops &ops, const Array &x, int dim, int position, float theta) {
            ie::Floats rotated(x.data(), x.data() + x.size());
            ops.rope(rotated, dim, position, theta);
            return as_array(rotated, {x.shape(), x.shape() + x.ndim()});
          })
      .def("softmax",
           [](ie::Ops &ops, const Array &x) {
             return as_array(ops.softmax(view(x)), {x.size()});
           })
      .def("attention",
           [](ie::Ops &ops, const Array &q, const Array &k, const Array &v,
              int kv_heads, int dim, bool tiled) {
             return as_array(
                 ops.attention(view(q), view(k), view(v), kv_heads, dim, tiled),
                 {q.shape(), q.shape() + q.ndim()});
           })
      .def("linear", [](ie::Ops &ops, const Array &x, const Array &weights,
                        const Array &bias, const std::string &format,
                        int group) {
        if (weights.ndim() != 2 || x.ndim() != 2 ||
            x.shape(1) != weights.shape(1)) {
          throw std::invalid_argument("expected x[N,K] and weights[M,K]");
        }
        ie::Matrix matrix(
            weights.shape(0), weights.shape(1),
            ie::Floats(weights.data(), weights.data() + weights.size()),
            ie::parse_format(format), group);
        return as_array(ops.linear(matrix, view(x), x.shape(0), view(bias)),
                        {x.shape(0), weights.shape(0)});
      });
}
