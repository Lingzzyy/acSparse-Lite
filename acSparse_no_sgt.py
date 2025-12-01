import time
import math
import mindspore as ms
import numpy as np
from mindspore import Tensor, COOTensor, ops
from mindspore import context

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend", device_id=4)

# def get_block_h(sp_matrix_row_num):
#     block_size_h = 128
#     if(sp_matrix_row_num < 1024):
#         block_size_h = 256
#     elif(sp_matrix_row_num < 2048):
#         block_size_h = 512
#     elif(sp_matrix_row_num < 4096):
#         block_size_h = 1024
#     elif(sp_matrix_row_num < 8192):
#         block_size_h = 2048
#     elif(sp_matrix_row_num < 16384):
#         block_size_h = 4096
#     else:
#         block_size_h = 8192
#     return block_size_h

# def get_batch_size(sp_matrix_size, dim):
#     batch_size = 0
#     TC_block_size = 2 * sp_matrix_size / (1024*1024*1024)
#     print(" TC_block_size : ",TC_block_size)

#     if(TC_block_size < 4):
#         if(dim <= 128):
#             batch_size = 32*1024*1024
#         elif(dim <= 256):
#             batch_size = 16*1024*1024
#         else:
#             batch_size = 8*1024*1024
#     elif(TC_block_size < 8):
#         if(dim <= 128):
#             batch_size = 16*1024*1024
#         elif(dim <= 256):
#             batch_size = 8*1024*1024
#         else:
#             batch_size = 4*1024*1024
#     elif(TC_block_size < 12):
#         if(dim <= 128):
#             batch_size = 8*1024*1024
#         elif(dim <= 256):
#             batch_size = 4*1024*1024
#         else:
#             batch_size = 2*1024*1024
#     else:
#         if(dim <= 128):
#             batch_size = 4*1024*1024
#         elif(dim <= 256):
#             batch_size = 2*1024*1024
#         else:
#             batch_size = 1*1024*1024
    
#     return batch_size
def transform_edge_list_python(
    A1_origin_col_index: Tensor, 
    A11_edgeList: Tensor
) -> Tensor:
    """
    利用 Python+NumPy，将 A11_edgeList 中的每个元素，替换为在 A1_origin_col_index 中的下标。
    假设 A11_edgeList 的所有值都能在 A1_origin_col_index 中找到。
    """

    # 1) 将张量转成 NumPy
    origin_col_index_np = A1_origin_col_index.asnumpy()
    edge_list_np = A11_edgeList.asnumpy()
    
    # 2) 创建一个字典 {元素值: 该值在 origin_col_index_np 中的下标}
    #    如 A1_origin_col_index = [0,3,5,7] -> mapping = {0:0, 3:1, 5:2, 7:3}
    mapping_dict = {val: idx for idx, val in enumerate(origin_col_index_np)}

    # 3) 对 A11_edgeList 的每个元素，查字典并替换
    transformed_np = [mapping_dict[val] for val in edge_list_np]

    # 4) 转回 MindSpore Tensor
    return ms.Tensor(transformed_np, dtype=A11_edgeList.dtype)
    # Block_nodePointer = A11_nodePointer[start : end]
    # Block_edgeList = A11_edgeList_cur[A11_nodePointer[start]:A11_nodePointer[end] - 1]
def build_sparse_A11(
    A11_row_len: int,
    A11_col_len: int,
    A11_nodePointer: Tensor,
    A11_edgeList_cur: Tensor,
    Block_H: int
):
    num_window = A11_row_len // Block_H
    remain = A11_row_len % Block_H
    if remain != 0:
        num_window += 1
    result = ops.zeros((A11_row_len, A11_col_len), ms.float16)

    for window_idx in range(num_window):

        start = window_idx * Block_H
        end = min((window_idx + 1) * Block_H, len(A11_nodePointer)-1)

        Block_nodePointer = A11_nodePointer[start : end + 1]
        Block_edgeList = A11_edgeList_cur[A11_nodePointer[start] : A11_nodePointer[end]]

        print(Block_nodePointer)
        print(Block_edgeList)
        Block_nodePointer_np = Block_nodePointer.asnumpy()
        Block_edgeList_np = Block_edgeList.asnumpy()

        Block_src_idx, Block_dst_idx = csr_to_coo(Block_nodePointer_np, Block_edgeList_np)
        Block_src_idx = Tensor(Block_src_idx, ms.int32)
        print(Block_src_idx)
        print("Block_src_idx size: ", len(Block_src_idx))

        Block_dst_idx = Tensor(Block_dst_idx, ms.int32)
        print(Block_dst_idx)
        print("Block_dst_idx size: ", len(Block_dst_idx))

        indices = ops.Stack(axis=1)((Block_dst_idx, Block_src_idx))
        values = Tensor(np.ones(len(Block_src_idx), np.float16))
        shape = (end - start, A11_col_len)
        coo_tensor = COOTensor(indices, values, shape)
        sub_sparse_A = coo_tensor.to_dense()
        print("sub_sparse_A.shape: ", sub_sparse_A.shape)
        result[start:end,] = sub_sparse_A

    print("result shape : ",result.shape)
    return result

def build_sparse_A11_list_COO(
    nodePointer: Tensor,
    blockPartition: Tensor,
    edgeToColumn: Tensor,
    edgeToRow: Tensor,
    BLK_H: int,
    BLK_W: int
):
    sparse_A_list = []
    numNodes = nodePointer.shape[0] - 1
    for winId in range(blockPartition.shape[0]):
        # print("windId : ", winId)
        # 获取当前行窗口的 TC 块数量
        num_TC_blocks = int(blockPartition[winId].asnumpy().item())
        
        eIdx_start = int(nodePointer[winId * BLK_H].asnumpy().item())
        eIdx_end = int(nodePointer[min((winId + 1) * BLK_H, numNodes)].asnumpy().item())
        
        row_index = edgeToRow[eIdx_start: eIdx_end]
        row_index -= winId * BLK_H
        col_index = edgeToColumn[eIdx_start: eIdx_end]
        
        indices = ops.Stack(axis=1)((row_index, col_index))
        values = Tensor(np.ones(eIdx_end - eIdx_start, np.float16))
        shape = (BLK_H, BLK_W * num_TC_blocks)
        coo_tensor = COOTensor(indices, values, shape)
        
        sparse_A = coo_tensor.to_dense()

        sparse_A_list.append(sparse_A)
    
    return sparse_A_list

def csr_to_coo(nodePointer, edgeList):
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

def aic_spmm(x: Tensor, 
             sparse_matrix: Tensor, 
             origin_col_index: Tensor):
    print("origin_col_index shape:", origin_col_index.shape)
    sub_dense_matrix = x[origin_col_index]
    result = ops.matmul(sparse_matrix, sub_dense_matrix)
    print("result shape: ", result.shape)
    return result

def aiv_spmm_minibatch(x, src_idx, dst_idx, n_nodes, batch_size):
    """
    批次处理的 Sparse-Dense 矩阵乘法 (SPMM)。
    
    参数：
        x (Tensor): 节点特征矩阵，形状为 (n_nodes, feature_dim)。
        src_idx (Tensor): 边的源节点索引，形状为 (n_edges,)。
        dst_idx (Tensor): 边的目标节点索引，形状为 (n_edges,)。
        n_nodes (int): 节点总数。
        batch_size (int): 每次处理的边数。
    
    返回：
        Tensor: 聚合后的节点特征矩阵，形状为 (n_nodes, feature_dim)。
    """
    # 初始化所需算子
    SCATTER_ADD = ops.TensorScatterAdd()
    RESHAPE = ops.Reshape()
    ZEROS = ops.Zeros()
    
    # 初始化输出张量
    output_shape = (n_nodes,) + x.shape[1:]  # 输出形状
    output = ZEROS(output_shape, x.dtype)  # 零初始化

    # 获取总边数
    total_edges = src_idx.shape[0]
    
    # 分批次处理边的索引
    for start_idx in range(0, total_edges, batch_size):
        end_idx = min(start_idx + batch_size, total_edges)
        # 当前批次的索引
        batch_src_idx = src_idx[start_idx:end_idx]
        batch_dst_idx = dst_idx[start_idx:end_idx]
        # 将目标索引调整为二维
        batch_dst_idx_reshaped = RESHAPE(batch_dst_idx, (-1, 1))
        # 收集源节点特征
        batch_features = x[batch_src_idx] 
        # 执行 TensorScatterAdd 累加
        output = SCATTER_ADD(output, batch_dst_idx_reshaped, batch_features)
    return output

def reindex(
    c11: Tensor,
    c12: Tensor,
    c2: Tensor,
    A11_origin_row_index: Tensor,
    A12_origin_row_index: Tensor
):
    SCATTER_ADD = ops.TensorScatterAdd()
    SHAPE = ops.Shape()
    RESHAPE = ops.Reshape()
    
    A11_origin_row_index = RESHAPE(A11_origin_row_index, (SHAPE(A11_origin_row_index)[0], 1))
    A12_origin_row_index = RESHAPE(A12_origin_row_index, (SHAPE(A12_origin_row_index)[0], 1))
    
    c2 = SCATTER_ADD(c2, A11_origin_row_index, c11)
    c2 = SCATTER_ADD(c2, A12_origin_row_index, c12)
    
    return c2
    
def main():
    # 创建样例输入数据
    # dataset_name = 'amazon-products'
    # 'cora', 'flickr', 'ogbn-arxiv', 'reddit', 'yelp', 'amazon-products', 'ogbn-products'
    # 'wiki-RfA', 'higgs-twitter', 
    dataset_name = 'reddit'
    A_nodePointer_np = np.fromfile(f'./data_save/{dataset_name}/origin/A_nodePointer_tensor.bin', dtype=np.int32)

    A1_origin_col_index_np = np.fromfile(f'./data_save/{dataset_name}/A1/A1_origin_col_index.bin', dtype=np.int32)
    A1_origin_col_index = Tensor(A1_origin_col_index_np, ms.int32)

    # A11 计算参数
    A11_nodePointer_np = np.fromfile(f'./data_save/{dataset_name}/A11/A11_nodePointer_tensor.bin', dtype=np.int32)
    A11_edgeList_np = np.fromfile(f'./data_save/{dataset_name}/A11/A11_edgeList_tensor.bin', dtype=np.int32)
    A11_blockPartition_np = np.fromfile(f'./data_save/{dataset_name}/A11/A11_block_partition.bin', dtype=np.int32)
    A11_edgeToColumn_np = np.fromfile(f'./data_save/{dataset_name}/A11/A11_edge_to_column.bin', dtype=np.int32)
    A11_edgeToRow_np = np.fromfile(f'./data_save/{dataset_name}/A11/A11_edge_to_row.bin', dtype=np.int32)
    A11_origin_row_index = np.fromfile(f'./data_save/{dataset_name}/A11/A11_origin_row_index.bin', dtype=np.int32)
    
    A11_nodePointer = Tensor(A11_nodePointer_np, ms.int32)
    A11_edgeList = Tensor(A11_edgeList_np, ms.int32)  # 边列表，表示连接的节点ID
    A11_blockPartition = Tensor(A11_blockPartition_np, ms.int32)
    A11_origin_row_index = Tensor(A11_origin_row_index, ms.int32)

    A11_edgeToColumn = Tensor(A11_edgeToColumn_np, ms.int32)  # 每条边对应的列索引
    A11_edgeToRow = Tensor(A11_edgeToRow_np, ms.int32)  # 每条边对应的行索引

    A11_numNodes = A11_nodePointer.shape[0] - 1
    A11_numEdges = A11_edgeList.shape[0]

    A11_row_index, A11_col_index = csr_to_coo(A11_nodePointer_np, A11_edgeList_np)
    A11_row_index = Tensor(A11_row_index, ms.int32)
    A11_col_index = Tensor(A11_col_index, ms.int32)
    
    # A12 计算参数
    A12_nodePointer_np = np.fromfile(f'./data_save/{dataset_name}/A12/A12_nodePointer_tensor.bin', dtype=np.int32)
    A12_edgeList_np = np.fromfile(f'./data_save/{dataset_name}/A12/A12_edgeList_tensor.bin', dtype=np.int32)
    A12_origin_row_index = np.fromfile(f'./data_save/{dataset_name}/A12/A12_origin_row_index.bin', dtype=np.int32)
    A12_n_nodes = len(A12_nodePointer_np) - 1
    
    A12_src_idx, A12_dst_idx = csr_to_coo(A12_nodePointer_np, A12_edgeList_np)
    A12_origin_row_index = Tensor(A12_origin_row_index, ms.int32)
    A12_src_idx = Tensor(A12_src_idx, ms.int32)
    A12_dst_idx = Tensor(A12_dst_idx, ms.int32)
    
    # A2 计算参数
    A2_nodePointer_np = np.fromfile(f'./data_save/{dataset_name}/A2/A2_nodePointer_tensor.bin', dtype=np.int32)
    A2_edgeList_np = np.fromfile(f'./data_save/{dataset_name}/A2/A2_edgeList_tensor.bin', dtype=np.int32)
    A2_n_nodes = len(A2_nodePointer_np) - 1
    
    A2_src_idx, A2_dst_idx = csr_to_coo(A2_nodePointer_np, A2_edgeList_np)
    A2_src_idx = Tensor(A2_src_idx, ms.int32)
    A2_dst_idx = Tensor(A2_dst_idx, ms.int32)
    
    del A11_nodePointer_np, A11_edgeList_np, A11_blockPartition_np, A11_edgeToRow_np, A11_edgeToColumn_np
    del A12_nodePointer_np, A12_edgeList_np
    del A2_nodePointer_np, A2_edgeList_np
    
    # 输入特征矩阵，初始化为随机值
    np.random.seed(42)
    embedding_dim = 256 # 嵌入维度，需为BLK_H的整数倍
    input_features = Tensor(np.random.rand(len(A_nodePointer_np) - 1, embedding_dim), ms.float16)
    print("input_features: \n", input_features)
    
    # 前处理
    # max_num_TC_blocks = max(A11_blockPartition.asnumpy()) # 获取最大 TC 块数
    # # BLK_H = get_block_h(A11_numNodes)
    # # BLK_W = 32
    # print("BLK_H :", BLK_H)
    # print("max_num_TC_blocks : ", max_num_TC_blocks)
    
    # 稠密化
    A11_row_len = len(A11_nodePointer) - 1
    A11_col_len = len(A1_origin_col_index)

    start_sparse2dense = time.time()
    A11_edgeList_cur = transform_edge_list_python(A1_origin_col_index, A11_edgeList)
    Block_H = 8192

    sparse_A11 = build_sparse_A11(A11_row_len, A11_col_len, A11_nodePointer, A11_edgeList_cur, Block_H)
    end_sparse2dense = time.time()
    print(sparse_A11)
    print(f"Sparse to dense time for result1: {end_sparse2dense - start_sparse2dense:.4f} seconds")
    
    # 索引建立
    # start_index = time.time()
    # A11_edge_arrays = prepare_edge_arrays(A11_edgeList, A11_nodePointer, A11_numNodes, BLK_H)
    # print(A11_edge_arrays)
    # end_index = time.time()
    # print(f"Execution time for edge_arrays: {(end_index - start_index):.4f} seconds")

    # max_edge_array = max(edge_array.size for edge_array in A11_edge_arrays)
    # print("max_edge_array : ", max_edge_array)
    # print("A11_numNodes : ", A11_numNodes)
    
    # A11_total_size = sum(row_window.size for row_window in sparse_A11_list)
    # print("A11_total_size : ", A11_total_size)

    batch_size = 8*1024*1024
    print("batch_size : ", batch_size)
    total_time = 0
    # ms_profiler = ms.Profiler(profiler_level=0, aicore_metrics=1, profile_memory=True, l2_cache=True, hbm_ddr=True, pcie=True, output_path="./prof_data")
    num_runs = 15
    for i in range(num_runs):
        start_time = time.time()
        # cube 计算(c11)
        c11 = aic_spmm(input_features, sparse_A11, A1_origin_col_index)
        # print("c11 shape: ", c11.shape)
        # vector 计算(c12)
        c12 = aiv_spmm_minibatch(input_features, A12_src_idx, A12_dst_idx, A12_n_nodes, batch_size)
        # print("c12 shape: ", c12.shape)
        # vector 计算(c2)
        c2 = aiv_spmm_minibatch(input_features, A2_src_idx, A2_dst_idx, A2_n_nodes, batch_size)
        # print("c12 shape: ", c2.shape)
        # 写回
        result = reindex(c11, c12, c2, A11_origin_row_index, A12_origin_row_index)
        print(result[0][0])
        end_time = time.time()
        if(i > 1):
            total_time += end_time - start_time
        print(f"Execution time : {(end_time - start_time):.6f} seconds")

        # if(i == num_runs - 1):
        # print(result)
    # ms_profiler.analyse()

    print(f"Average time : {(total_time)/(num_runs - 2):.6f} seconds")
    
# 执行主函数
if __name__ == "__main__":
    main()