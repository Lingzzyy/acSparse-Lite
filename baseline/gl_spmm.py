import mindspore as ms
from mindspore_gl import Graph, GraphField
from mindspore_gl.nn import GNNCell
from mindspore import Tensor
import mindspore.ops as ops

import time
import numpy as np

from mindspore import context
context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend", device_id=7)

class GraphAggregation(GNNCell):
    def __init__(self):
        """
        初始化图聚合层。
        """
        super().__init__()

    def construct(self, x, g: Graph):
        """
        构造图聚合的前向计算流程。
        
        Args:
            x (Tensor): 输入节点特征，形状为 (num_nodes, embedding_dim)。
            g (Graph): 图对象，用于聚合。
        
        Returns:
            Tensor: 聚合后的节点特征，形状为 (num_nodes, embedding_dim)。
        """
        x = ms.ops.Squeeze()(x)
        g.set_vertex_attr({"x": x})
        # Aggregation using g.sum
        for v in g.dst_vertex:
            v.x = g.sum([u.x for u in v.innbs])
        return [v.x for v in g.dst_vertex]

def GraphAggregation_gl(
    x,
    src_idx,
    dst_idx,
    n_nodes,
):    # 定义聚合操作
    SCATTER_ADD = ms.ops.TensorScatterAdd()
    GATHER = ms.ops.Gather()
    ZEROS = ms.ops.Zeros()
    SHAPE = ms.ops.Shape()
    RESHAPE = ms.ops.Reshape()

    # 调整索引形状，确保它们是二维的
    scatter_dst_idx = RESHAPE(dst_idx, (SHAPE(dst_idx)[0], 1))

    # 收集源节点特征
    SCATTER_INPUT_SNAPSHOT1 = GATHER(x, src_idx, 0)

    # 创建一个零张量作为目标节点的初始值
    x = SCATTER_ADD(
        ZEROS(
            (n_nodes,) + SHAPE(SCATTER_INPUT_SNAPSHOT1)[1:],
            SCATTER_INPUT_SNAPSHOT1.dtype
        ),
        scatter_dst_idx,
        SCATTER_INPUT_SNAPSHOT1
    )

    return x
    
def csr_to_coo(nodePointer, edgeList):
    """
    将CSR格式的行指针和边列表转换为COO格式的src_idx和dst_idx。

    Args:
        nodePointer (numpy.ndarray): CSR格式的行指针，形状为 (num_nodes + 1,)
        edgeList (numpy.ndarray): CSR格式的列索引（边列表），形状为 (num_edges,)

    Returns:
        src_idx (numpy.ndarray): COO格式的源节点索引，形状为 (num_edges,)
        dst_idx (numpy.ndarray): COO格式的目标节点索引，形状为 (num_edges,)
    """
    # 初始化源节点和目标节点索引列表
    src_idx = []
    dst_idx = []
    
    # 遍历所有节点，生成对应的COO格式的索引
    num_nodes = len(nodePointer) - 1
    for node in range(num_nodes):
        # print("node:", node)
        start_idx = nodePointer[node]
        end_idx = nodePointer[node + 1]
        neighbors = edgeList[start_idx:end_idx]
        
        # 对于每个邻居节点，记录源节点和目标节点
        for neighbor in neighbors:
            src_idx.append(node)
            dst_idx.append(neighbor)
    
    # 将列表转换为numpy数组
    src_idx = np.array(src_idx, dtype=np.int32)
    dst_idx = np.array(dst_idx, dtype=np.int32)
    
    return src_idx, dst_idx

def csr_to_coo_repeat(nodePointer, edgeList):
    """
    使用向量化操作将 CSR 格式转换为 COO 格式。

    Args:
        nodePointer (numpy.ndarray): CSR 格式的行指针，形状为 (num_nodes + 1,)
        edgeList (numpy.ndarray): CSR 格式的列索引（边列表），形状为 (num_edges,)

    Returns:
        src_idx (numpy.ndarray): COO 格式的源节点索引
        dst_idx (numpy.ndarray): COO 格式的目标节点索引
    """
    # 使用 np.repeat 生成源节点索引
    print("repeat start")
    dst_idx = np.repeat(np.arange(len(nodePointer) - 1, dtype=np.int32), np.diff(nodePointer).astype(np.int32))
    print("repeat over")
    src_idx = edgeList
    
    src_idx = np.array(src_idx, dtype=np.int32)
    dst_idx = np.array(dst_idx, dtype=np.int32)
    
    return src_idx, dst_idx


def main():
    # dataset_name = 'amazon-products'
    # 'cora', 'flickr', 'ogbn-arxiv', 'reddit', 'yelp', 'amazon-products', 'ogbn-products'
    # 'wiki-RfA', 'higgs-twitter'
    dataset_name = 'yelp'
    
    nodePointer_np = np.fromfile(f'../data_save/{dataset_name}/origin/A_nodePointer_tensor.bin', dtype=np.int32)
    edgeList_np = np.fromfile(f'../data_save/{dataset_name}/origin/A_edgeList_tensor.bin', dtype=np.int32)
    
    nodePointer = Tensor(nodePointer_np, ms.int32)
    edgeList = Tensor(edgeList_np, ms.int32)  # 边列表，表示连接的节点ID
    embedding_dim = 256
    
    n_nodes = nodePointer.shape[0] - 1
    n_edges = edgeList.shape[0]
    
    src_idx, dst_idx = csr_to_coo_repeat(nodePointer_np, edgeList_np)
    src_idx = Tensor(src_idx, ms.int32)
    dst_idx = Tensor(dst_idx, ms.int32)
    
    print("src_idx shape : ", src_idx.shape)
    print("dst_idx shape : ", dst_idx.shape)
    np.random.seed(42)
    node_feat = Tensor(np.random.rand((len(nodePointer) - 1), embedding_dim), ms.float16)
    print("input feature:\n", node_feat)
    
    graph_field = GraphField(src_idx, dst_idx, n_nodes, n_edges)
    graph_agg = GraphAggregation()
    
    print("Data load over!!")
    total_time = 0
    num_runs = 15
    # ms_profiler = ms.Profiler(profiler_level=0, aicore_metrics=1, profile_memory=True, l2_cache=True, hbm_ddr=True, pcie=True, output_path="./prof_gl")
    for i in range(num_runs):
        start_time = time.time()
        ret = graph_agg(node_feat, *graph_field.get_graph())
        print(ret[0][0])
        end_time = time.time()
        if(i > 0):
            total_time += end_time - start_time
        print(f"Execution time : {(end_time - start_time):.4f} seconds")
    # ms_profiler.analyse()
    print(f"Execution time for gl: {total_time/(num_runs - 1):.4f} seconds")

    
# 执行主函数
if __name__ == "__main__":
    main()