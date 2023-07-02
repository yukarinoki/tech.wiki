# ONNXの書き換え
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