#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "roboracer_common/action_map.hpp"
#include "roboracer_common/track.hpp"

namespace py = pybind11;

PYBIND11_MODULE(roboracer_common, module) {
    module.doc() = "Python bindings for the shared C++ racing core";

    py::enum_<roboracer_common::LongitudinalAction>(module,
                                                    "LongitudinalAction")
        .value("ACCELERATION",
               roboracer_common::LongitudinalAction::ACCELERATION)
        .value("VELOCITY", roboracer_common::LongitudinalAction::VELOCITY);

    py::enum_<roboracer_common::SteeringAction>(module, "SteeringAction")
        .value("STEERING_ANGLE",
               roboracer_common::SteeringAction::STEERING_ANGLE)
        .value("STEERING_VELOCITY",
               roboracer_common::SteeringAction::STEERING_VELOCITY);

    py::class_<roboracer_common::DriveCommand>(module, "DriveCommand")
        .def(py::init<>())
        .def_readwrite("steering_angle",
                       &roboracer_common::DriveCommand::steering_angle)
        .def_readwrite("steering_angle_velocity",
                       &roboracer_common::DriveCommand::steering_angle_velocity)
        .def_readwrite("speed", &roboracer_common::DriveCommand::speed)
        .def_readwrite("acceleration",
                       &roboracer_common::DriveCommand::acceleration);

    py::class_<roboracer_common::EnvActionSpec>(module, "EnvActionSpec")
        .def(py::init<roboracer_common::LongitudinalAction,
                      roboracer_common::SteeringAction>())
        .def_readwrite("longitudinal",
                       &roboracer_common::EnvActionSpec::longitudinal)
        .def_readwrite("steering", &roboracer_common::EnvActionSpec::steering);

    module.def("apply_drive_command", &roboracer_common::apply_drive_command,
               py::arg("command"), py::arg("spec"));

    py::class_<roboracer_common::CartesianPose>(module, "CartesianPose")
        .def(py::init<double, double, double>(), py::arg("x") = 0.0,
             py::arg("y") = 0.0, py::arg("psi") = 0.0)
        .def_readwrite("x", &roboracer_common::CartesianPose::x)
        .def_readwrite("y", &roboracer_common::CartesianPose::y)
        .def_readwrite("psi", &roboracer_common::CartesianPose::psi);

    py::class_<roboracer_common::FrenetPoint>(module, "FrenetPoint")
        .def(py::init<double, double, double>(), py::arg("s") = 0.0,
             py::arg("d") = 0.0, py::arg("heading_error") = 0.0)
        .def_readwrite("s", &roboracer_common::FrenetPoint::s)
        .def_readwrite("d", &roboracer_common::FrenetPoint::d)
        .def_readwrite("heading_error",
                       &roboracer_common::FrenetPoint::heading_error);

    py::class_<roboracer_common::Track>(module, "Track")
        .def_static("from_yaml", &roboracer_common::Track::from_yaml)
        .def("to_frenet", &roboracer_common::Track::to_frenet)
        .def("to_cartesian", &roboracer_common::Track::to_cartesian)
        .def("curvature_at", &roboracer_common::Track::curvature_at)
        .def("length", &roboracer_common::Track::length)
        .def("is_inside", &roboracer_common::Track::is_inside);
}
