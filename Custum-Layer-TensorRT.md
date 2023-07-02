## ONNXの書き換え
`onnx-graphsurgeon`を使って`op_type`をrenameする
``` python
import onnx_graphsurgeon as gs

def _do_graph_surgery(raw_model_path, trt_model_path):
    graph = gs.import_onnx(onnx.load(raw_model_path))

    # Replace unsupported Hardmax with our CustomHardmax op
    for node in graph.nodes:
        if node.op == 'Hardmax':
            node.op = 'CustomHardmax'
            hardmax_node = node
    node_by_name = {node.name : node for node in graph.nodes}

    # Separate the old subgraph which will be deleted with graph.cleanup()
    hardmax_node.o().inputs.clear()

    graph.cleanup().toposort()
    onnx.save(gs.export_onnx(graph), trt_model_path)
```

## Plugin(Custom Layer)の登録
`main`で`.so`をロードするだけで登録される。
```python
def main():
    # Load the shared object file containing the Hardmax plugin implementation.
    # By doing this, you will also register the Hardmax plugin with the TensorRT
    # PluginRegistry through use of the macro REGISTER_TENSORRT_PLUGIN present
    # in the plugin implementation. Refer to plugin/customHardmaxPlugin.cpp for more details.
    load_plugin_lib()
```

```python
import os
import ctypes

WORKING_DIR = os.environ.get("TRT_WORKING_DIR") or os.path.dirname(os.path.realpath(__file__))
HARDMAX_PLUGIN_LIBRARY_NAME = "libcustomHardmaxPlugin.so"
HARDMAX_PLUGIN_LIBRARY = [os.path.join(WORKING_DIR, "build", HARDMAX_PLUGIN_LIBRARY_NAME)]

def load_plugin_lib():
    for plugin_lib in HARDMAX_PLUGIN_LIBRARY:
        if os.path.isfile(plugin_lib):
             ctypes.CDLL(plugin_lib, winmode=0)
             return
```


### Hardmax.cpp
`REGISTER_TENSORRT_PLUGIN`がloadの瞬間に実行されて、REGISTERされる
```c++
// Static class fields initialization
PluginFieldCollection HardmaxPluginCreator::mFC{};
std::vector<PluginField> HardmaxPluginCreator::mPluginAttributes;

REGISTER_TENSORRT_PLUGIN(HardmaxPluginCreator);
```

## TensorRTがCustom Layerを探索する

`C++`で以下のようなパラメータを設定すると、ONNXの`op_type == "CustomHardmax"`のレイヤーがこのpluginを使ってengine化される
```cpp
REGISTER_TENSORRT_PLUGIN(HardmaxPluginCreator);

namespace
{
constexpr char const* kHARDMAX_NAME{"CustomHardmax"};
constexpr char const* kHARDMAX_VERSION{"1"};
} // namespace

char const* HardmaxPlugin::getPluginType() const noexcept
{
    return kHARDMAX_NAME;
}

char const* HardmaxPlugin::getPluginVersion() const noexcept
{
    return kHARDMAX_VERSION;
}
```