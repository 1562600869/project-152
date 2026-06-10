CXX = clang++
# Find an SDK that has C++ headers
SDK_PATH := $(shell for sdk in "$$(xcrun --show-sdk-path 2>/dev/null)" \
	/Library/Developer/CommandLineTools/SDKs/MacOSX15.sdk \
	/Library/Developer/CommandLineTools/SDKs/MacOSX14.sdk; do \
	[ -f "$$sdk/usr/include/c++/v1/iostream" ] && echo "$$sdk" && break; done)
CXXFLAGS = -std=c++17 -Wall -Wextra -O2 -isysroot $(SDK_PATH) \
	-I$(SDK_PATH)/usr/include/c++/v1
TARGET = token_counter
SRC = token_counter.cpp

all: $(TARGET)

$(TARGET): $(SRC) tiktoken.h
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRC)

run: $(TARGET)
	./$(TARGET) sample.txt

clean:
	rm -f $(TARGET)

.PHONY: all run clean
