#!/bin/sh
# Собрать модуль curio._native (Rust) и положить его в пакет рядом с .py-файлами.
# CURIO_JOBS — сколько процессов компилятора (по умолчанию 4).
set -e
cd "$(dirname "$0")"
cargo build --release -p curio-py -j "${CURIO_JOBS:-4}"
cp target/release/lib_native.so _native.abi3.so.part
mv _native.abi3.so.part _native.abi3.so
echo "curio._native собран: $(pwd)/_native.abi3.so"
