# ./clean.ps1
# mkdir build
cd build
cmake ..
cmake --build . --target clean
cmake --build .
./Debug/add_one.exe
cd ..
