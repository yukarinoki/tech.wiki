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

`C++`で以下のパラメータを設定すると、ONNXの`op_type == "CustomHardmax"`のレイヤーがこのpluginを使ってengine化される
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

## pluginのclass定義

```c++
class HardmaxPlugin final : public nvinfer1::IPluginV2DynamicExt
{
public:
    HardmaxPlugin() = delete;
    HardmaxPlugin(int32_t axis);
    HardmaxPlugin(void const* serialData, size_t serialLength);
    ~HardmaxPlugin() override;

    template <typename TDataType>
    TDataType const* pointer_const_cast(void const* const p);

    template <typename TDataType>
    TDataType* pointer_cast(void* p);

    int32_t getNbOutputs() const noexcept override;

    // DynamicExt plugins returns DimsExprs class instead of Dims
    nvinfer1::DimsExprs getOutputDimensions(int32_t index, nvinfer1::DimsExprs const* inputs, int32_t nbInputDims,
        nvinfer1::IExprBuilder& exprBuilder) noexcept override; // determine output dims based on input info

    int32_t initialize() noexcept override;

    void terminate() noexcept override;

    size_t getWorkspaceSize(nvinfer1::PluginTensorDesc const* inputs, int32_t nbInputs,
        nvinfer1::PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

    int32_t enqueue(nvinfer1::PluginTensorDesc const* inputDesc, nvinfer1::PluginTensorDesc const* outputDesc,
        void const* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

    size_t getSerializationSize() const noexcept override;

    void serialize(void* buffer) const noexcept override;

    bool supportsFormatCombination(
        int32_t pos, nvinfer1::PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;

    char const* getPluginType() const noexcept override;

    char const* getPluginVersion() const noexcept override;

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override;

    void destroy() noexcept override;

    nvinfer1::DataType getOutputDataType(
        int32_t index, nvinfer1::DataType const* inputTypes, int32_t nbInputs) const noexcept override;

    void attachToContext(
        cudnnContext* cudnn, cublasContext* cublas, nvinfer1::IGpuAllocator* allocator) noexcept override;

    void detachFromContext() noexcept override;

    void setPluginNamespace(char const* pluginNamespace) noexcept override;

    char const* getPluginNamespace() const noexcept override;

    void configurePlugin(nvinfer1::DynamicPluginTensorDesc const* in, int32_t nbInputs,
        nvinfer1::DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;

private:
    std::string mNamespace;

    // Number of elements in the axis along which hardmax is performed.
    int32_t mAxisSize{0};

    // Product of dimensions before and after mAxis.
    // For example, if the input dimensions are [3, 4, 5, 6, 7] and mAxis = 2,
    // then mDimProductOuter = 12 and mDimProductInner = 42.
    int32_t mDimProductOuter{1};
    int32_t mDimProductInner{1};

    cublasHandle_t mCublas;

    // Attributes
    // Axis along which to perform hardmax.
    // Can be negative initially, but once configurePlugin() is called it will
    // be converted to a positive axis.
    int32_t mAxis{-1};
};

class HardmaxPluginCreator : public nvinfer1::IPluginCreator
{
public:
    HardmaxPluginCreator();

    ~HardmaxPluginCreator() override = default;

    char const* getPluginName() const noexcept override;

    char const* getPluginVersion() const noexcept override;

    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override;

    nvinfer1::IPluginV2DynamicExt* createPlugin(
        char const* name, nvinfer1::PluginFieldCollection const* fc) noexcept override;

    nvinfer1::IPluginV2DynamicExt* deserializePlugin(
        char const* name, void const* serialData, size_t serialLength) noexcept override;

    void setPluginNamespace(char const* pluginNamespace) noexcept override;

    char const* getPluginNamespace() const noexcept override;

private:
    static nvinfer1::PluginFieldCollection mFC;
    static std::vector<nvinfer1::PluginField> mPluginAttributes;
    std::string mNamespace;
};

#endif // TRT_HARDMAX_PLUGIN_H
```