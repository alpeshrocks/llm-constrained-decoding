CXX := clang++
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  LIB_EXT := dylib
  SHLIB_FLAG := -dynamiclib
else
  LIB_EXT := so
  SHLIB_FLAG := -shared
  CXX := $(shell command -v clang++ >/dev/null 2>&1 && echo clang++ || echo g++)
endif

CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror
LIB_OUT := build/libbitmask.$(LIB_EXT)
TEST_OUT := build/test_bitmask
OMP_ENV := OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
HEAVY := ../build-queue/heavy.py

.PHONY: build-cpp setup lint format typecheck test check demo results report clean

build-cpp:
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(SHLIB_FLAG) -fPIC cpp/bitmask_apply.cpp -o $(LIB_OUT)
	$(CXX) $(CXXFLAGS) cpp/bitmask_apply.cpp cpp/test_bitmask.cpp -o $(TEST_OUT)

setup:
	uv sync --dev

lint:
	uv run ruff check .

format:
	uv run ruff format --check .

typecheck:
	uv run mypy --strict src/

test: build-cpp
	./$(TEST_OUT)
	$(OMP_ENV) uv run pytest

check: lint format typecheck test

demo: build-cpp
	$(OMP_ENV) uv run llm-constrained demo

results: build-cpp
	@if [ -f "$(HEAVY)" ]; then \
		$(OMP_ENV) python3 "$(HEAVY)" --name llm-constrained-decoding --max-minutes 8 -- uv run llm-constrained bench; \
	else \
		$(OMP_ENV) uv run llm-constrained bench; \
	fi

report:
	uv run llm-constrained report

clean:
	rm -rf build .pytest_cache .mypy_cache .ruff_cache
