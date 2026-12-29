# Occlusion recovery with OpenVLA on a FAIRINO FR5

I placed a book between the camera and an orange, then asked the FR5 to put the orange in a bowl. The arm moved the book onto a plate first. Both grasps used the same OpenVLA policy.

## Detecting an occlusion

[vision_memory.py](vision_memory.py) records ten RGB-D frames from a fixed RealSense D435i. For each object detected with valid depth in at least seven frames, it saves a representative mask and the median depth.

When an apple or orange disappears, the code checks whether a book or cup covers more than 80% of the fruit’s last mask and is closer to the camera. If both qualify, it selects the one covering more of the fruit.

[task_manager.py](task_manager.py) tells the [FR5 client](integration/run_fr5_openvla.cpp) to move that object to the plate. Once I confirm the move, it checks the scene again. If the fruit is visible, it sends the original instruction.

## Offline tests

```bash
python3 -m pip install numpy opencv-python
python3 -m unittest -v test_memory_logic.py
```

## Robot setup

I used an RK3588 with Ubuntu 20.04 (aarch64) for [YOLOv8s-seg INT8](https://github.com/Qengineering/YoloV8-seg-NPU/tree/main/rk3588) inference.

| Component | Version |
| --- | --- |
| Python / NumPy / OpenCV | 3.8 / 1.17.4 / 4.2.0 |
| RKNN Toolkit Lite2 and runtime | 1.6.0 |
| RKNPU driver | 0.9.8 |
| librealsense with Python bindings | 2.54.2 |

Build the C++17 client with the FAIRINO C++ SDK, OpenCV, librealsense2, libcurl, nlohmann/json and pkg-config.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFAIRINO_SDK_DIR=/path/to/libfairino
cmake --build build --target run_fr5_openvla -j2
./build/run_fr5_openvla --self-test
cp .env.example .env
```

Fill in the camera serial number, policy URL, robot IP and gripper port in `.env`. Set `RKNN_MODEL_PATH` if your model is outside the [default path](.env.example). Run `source .env` in each terminal.

The client checks `/health` for the `fr5_dataset` normalization key and sends images and instructions to `/act`.

## Try the book and orange task

1. Place the orange in view and run `python3 vision_memory.py build`.
2. Check that the orange was detected. Enter `s`, move the book in front of the orange, then enter `e`. Keep the orange and camera fixed.
3. Check `memory/task_memory.json`. The orange should be `occluded` with `book` as its occluder. To inspect the live mask and depth coverage, run `python3 book_pose_viewer.py` and press `q` to close it before starting the task.

**Entering a valid instruction can move the arm.** Each motion stage opens the gripper and starts from `[130, -110, 130, -115, -90, -10]°`. Verify tool frame 2 and user frame 0, clear the path and keep the emergency stop within reach.

Run `python3 task_manager.py` and enter one of the two instructions verbatim.

```text
pick up the orange and place it on the bowl
pick up the apple and place it on the bowl
```

| Fruit state | Operator action |
| --- | --- |
| `occluded` | Enter `q` when the book or cup is on the plate. If the fruit reappears, enter `q` again once it is in the bowl. |
| `visible` | Enter `c` once the fruit is in the bowl. |
| `missing` | The arm stays still. Check the scene and run `python3 vision_memory.py reobserve`. |

[MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
