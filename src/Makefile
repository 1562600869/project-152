CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -pedantic

# macOS: pass SDK path and C++ include path so standard headers are found
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SDKROOT := $(shell xcrun --show-sdk-path 2>/dev/null)
  ifneq ($(SDKROOT),)
    CXXFLAGS += -isysroot $(SDKROOT) -isystem $(SDKROOT)/usr/include/c++/v1
  endif
endif

TARGET := token_counter

.PHONY: all clean run

all: $(TARGET)

$(TARGET): token_counter.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)

# Convenience: make run FILE=sample.txt VOCAB=../cl100k_base.tiktoken
run: $(TARGET)
	./$(TARGET) $(or $(FILE),sample.txt) $(or $(VOCAB),../cl100k_base.tiktoken)
