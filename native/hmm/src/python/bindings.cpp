#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>
#include "model/BaumWelch.h"
#include "model/Filtering.h"
#include "model/Persistence.h"
#include "model/ForwardBackward.h"
#include "model/Viterbi.h"
#include <sstream>
#include <locale>
namespace py=pybind11;
using namespace regime;
PYBIND11_MODULE(_hmm,m){
 py::class_<HMMParams>(m,"HMMParams")
 .def(py::init([](Eigen::VectorXd pi,Eigen::MatrixXd a,Eigen::MatrixXd mu,Eigen::MatrixXd variance){
   HMMParams p; p.n_states=pi.size();p.n_features=mu.cols();p.pi=std::move(pi);p.A=std::move(a);p.mu=std::move(mu);p.sigma=std::move(variance);
   if(!p.is_valid())throw std::invalid_argument("Invalid HMM parameters");return p;
 }),py::arg("pi"),py::arg("transition"),py::arg("means"),py::arg("variances"))
 .def_property_readonly("pi",[](const HMMParams& p){return p.pi;})
 .def_property_readonly("transition",[](const HMMParams& p){return p.A;})
 .def_property_readonly("means",[](const HMMParams& p){return p.mu;})
 .def_property_readonly("variances",[](const HMMParams& p){return p.sigma;})
 .def_readonly("n_states",&HMMParams::n_states)
 .def_readonly("n_features",&HMMParams::n_features)
 .def("dumps",[](const HMMParams& p){std::ostringstream s;save_model(s,p);return s.str();})
 .def_static("loads",[](const std::string& data){std::istringstream s(data);s.imbue(std::locale::classic());return load_model(s);});
 py::class_<TrainingResult>(m,"TrainingResult")
 .def_property_readonly("params",[](const TrainingResult& r){return r.params;})
 .def_readonly("log_likelihoods",&TrainingResult::log_likelihoods)
 .def_readonly("n_iterations",&TrainingResult::n_iterations)
 .def_readonly("converged",&TrainingResult::converged);
 m.def("train",&baum_welch_multi_restart,py::arg("observations"),py::arg("n_states"),py::arg("n_restarts")=3,py::arg("max_iter")=300,py::arg("tol")=1e-6,py::arg("seed")=42,py::call_guard<py::gil_scoped_release>());
 m.def("filter_states",&filter_states,py::call_guard<py::gil_scoped_release>());
 m.def("forecast_states",&forecast_states,py::call_guard<py::gil_scoped_release>());
 m.def("smooth_states",[](const HMMParams& p,const Eigen::MatrixXd& x){return forward_backward(p,x).gamma;},py::call_guard<py::gil_scoped_release>());
 m.def("log_likelihood",[](const HMMParams& p,const Eigen::MatrixXd& x){return forward_backward(p,x).log_likelihood;},py::call_guard<py::gil_scoped_release>());
 m.def("decode",[](const HMMParams& p,const Eigen::MatrixXd& x){return viterbi(p,x).states;},py::call_guard<py::gil_scoped_release>());
}
