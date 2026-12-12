# A tgmrf spec carries the interface version its DLL was compiled against; the
# engine refuses one of another version where the spec is used.

test_that("a tgmrf spec of another ABI version is refused", {
  load_cpp_fixture("tgmrf_stale_abi")
  v <- cpp_test_tgmrf_abi_version()
  cpp_test_tgmrf_register_with_abi("tulpa_test_stale_abi", v - 1L)
  expect_error(tulpa:::cpp_tgmrf_eval("tulpa_test_stale_abi", 0.1),
               "compiled against tulpa ABI version")
  expect_error(tulpa:::cpp_tgmrf_eval_mu("tulpa_test_stale_abi", 0.1),
               "compiled against tulpa ABI version")
  cpp_test_tgmrf_register_with_abi("tulpa_test_current_abi", v)
  expect_equal(tulpa:::cpp_tgmrf_eval("tulpa_test_current_abi", 0)$x, c(1, 1))
})
