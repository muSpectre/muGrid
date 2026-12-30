The C++ tests use doctest, fetched if it is not installed, instead of Boost.Test: Boost is no longer
needed, and the tests are built whenever they are enabled instead of being skipped without Boost
