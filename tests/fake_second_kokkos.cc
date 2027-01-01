// A stand-in for a second copy of Kokkos in the process: a library that
// exports a Kokkos symbol. muGrid has its own Kokkos built in and must
// refuse to start it next to this one (kokkos/kokkos_runtime.hh).

namespace Kokkos {
    __attribute__((visibility("default"))) bool is_initialized() noexcept {
        return false;
    }
}  // namespace Kokkos
