import time
import math
import mindspore as ms
import numpy as np
from mindspore import Tensor, COOTensor, ops
from mindspore import context

context.set_context(mode=context.PYNATIVE_MODE, device_target="Ascend", device_id=7)

def get_block_h(sp_matrix_row_num):
    block_size_h = 128
    if(sp_matrix_row_num < 1024):
        block_size_h = 256
    elif(sp_matrix_row_num < 2048):
        block_size_h = 512
    elif(sp_matrix_row_num < 4096):
        block_size_h = 1024
    elif(sp_matrix_row_num < 8192):
        block_size_h = 2048
    elif(sp_matrix_row_num < 16384):
        block_size_h = 4096
    else:
        block_size_h = 8192
    return block_size_h

def get_batch_size(sp_matrix_size, dim):
    batch_size = 0
    TC_block_size = 2 * sp_matrix_size / (1024*1024*1024)
    print(" TC_block_size : ",TC_block_size)

    if(TC_block_size < 4):
        if(dim <= 128):
            batch_size = 32*1024*1024
        elif(dim <= 256):
            batch_size = 16*1024*1024
        else:
            batch_size = 8*1024*1024
    elif(TC_block_size < 8):
        if(dim <= 128):
            batch_size = 16*1024*1024
        elif(dim <= 256):
            batch_size = 8*1024*1024
        else:
            batch_size = 4*1024*1024
    elif(TC_block_size < 12):
        if(dim <= 128):
            batch_size = 8*1024*1024
        elif(dim <= 256):
            batch_size = 4*1024*1024
        else:
            batch_size = 2*1024*1024
    else:
        if(dim <= 128):
            batch_size = 4*1024*1024
        elif(dim <= 256):
            batch_size = 2*1024*1024
        else:
            batch_size = 1*1024*1024
    
    return batch_size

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

def prepare_edge_arrays(edgeList: Tensor, 
                        nodePointer: Tensor, 
                        numNodes: int,    
                        BLK_H: int,
                        ):
    """
    预处理 edgeList 数据，为每个 winId 创建对应的 edge_array。
    该函数返回一个 list，其中每个元素对应一个 winId 的 edge_array。
    """
    edge_arrays = []
    nodePointer_np = nodePointer.asnumpy()

    for winId in range((numNodes + BLK_H - 1) // BLK_H):  # 分块处理
        eIdx_start = int(nodePointer_np[winId * BLK_H])
        eIdx_end = int(nodePointer_np[min((winId + 1) * BLK_H, numNodes)])

        # 获取当前块的 edgeList 数据
        edge_array = edgeList[eIdx_start:eIdx_end]
        
        # 去重并排序
        edge_array = ops.Sort()(ops.Unique()(edge_array)[0])[0]
        
        # 将结果添加到 edge_arrays 列表中
        edge_arrays.append(edge_array)

    return edge_arrays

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

def spmm_sgt(
    sparse_A_list: list,       # 预先构建的稀疏矩阵列表
    edge_arrays: list,         # 已经预处理好的 edge_arrays，list 类型，每个元素对应一个 winId 的 edge_array
    blockPartition: Tensor,
    max_num_TC_blocks: int,
    numNodes: int,
    embedding_dim: int,
    input: Tensor,            # 输入特征矩阵
    BLK_H: int,
    BLK_W: int
):
    # 初始化结果矩阵
    result = ops.zeros((numNodes, embedding_dim), ms.float16)
    # 在循环外部初始化最大大小的 X_Tile
    max_X_Tile_width = int(BLK_W * max_num_TC_blocks)
    X_Tile = ops.zeros((max_X_Tile_width, embedding_dim), ms.float16)

    for winId in range(blockPartition.shape[0]):
        # 从预构建的列表中获取稀疏矩阵
        sparse_A = sparse_A_list[winId]
        num_TC_blocks = sparse_A.shape[1] // BLK_W
        # 获取当前 winId 对应的 edge_array
        edge_array = edge_arrays[winId]
        # 通过索引 gather 更新 X_Tile
        X_Tile[:len(edge_array), :] = input[edge_array]
        # 矩阵乘法
        result_tmp = ops.matmul(sparse_A, X_Tile[:BLK_W * num_TC_blocks, :])
        # 写入结果矩阵
        start_row = winId * BLK_H
        end_row = min((winId + 1) * BLK_H, numNodes)
        result[start_row:end_row, :] = result_tmp[:end_row - start_row, :]

    return result[:numNodes, :]

def vector_spmm(
    x,
    src_idx,
    dst_idx,
    n_nodes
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
    # 'olafu','mip1','dawson5','mycielskian15','mycielskian17','nd12k','human_gene1','pattern1',
    dataset_name =  'dawson5'
    A_nodePointer_np = np.fromfile(f'./data_save/{dataset_name}/origin/A_nodePointer_tensor.bin', dtype=np.int32)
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
    max_num_TC_blocks = max(A11_blockPartition.asnumpy()) # 获取最大 TC 块数
    BLK_H = get_block_h(A11_numNodes)
    BLK_H = 8192
    BLK_W = 32
    batch_size = 2*1024*1024
    print("batch_size : ", batch_size)

    print("BLK_H :", BLK_H)
    print("max_num_TC_blocks : ", max_num_TC_blocks)
    
    # 稠密化
    start_sparse2dense = time.time()
    sparse_A11_list = build_sparse_A11_list_COO(
        A11_nodePointer, A11_blockPartition, A11_edgeToColumn, A11_edgeToRow, BLK_H, BLK_W
    )
    end_sparse2dense = time.time()
    print(f"Sparse to dense time for result1: {end_sparse2dense - start_sparse2dense:.4f} seconds")
    
    # 索引建立
    start_index = time.time()
    A11_edge_arrays = prepare_edge_arrays(A11_edgeList, A11_nodePointer, A11_numNodes, BLK_H)
    print(A11_edge_arrays)
    end_index = time.time()
    print(f"Execution time for edge_arrays: {(end_index - start_index):.4f} seconds")

    max_edge_array = max(edge_array.size for edge_array in A11_edge_arrays)
    print("max_edge_array : ", max_edge_array)
    print("A11_numNodes : ", A11_numNodes)
    
    A11_total_size = sum(row_window.size for row_window in sparse_A11_list)
    print("A11_total_size : ", A11_total_size)


    # cube_memory = 2*(A11_total_size + max_num_TC_blocks*32*embedding_dim + (len(A_nodePointer_np) - 1)*embedding_dim)
    # print("cube_memory : ", cube_memory)
    total_time = 0
    # ms_profiler = ms.Profiler(profiler_level=0, aicore_metrics=1, profile_memory=True, l2_cache=True, hbm_ddr=True, pcie=True, output_path="./prof_data")
    num_runs = 15
    for i in range(num_runs):
        start_time = time.time()
        # cube 计算(c11)
        start_c11 = time.time()
        c11 = spmm_sgt(
            sparse_A11_list, A11_edge_arrays, A11_blockPartition, max_num_TC_blocks, A11_numNodes, embedding_dim, input_features, BLK_H, BLK_W
            )
        print(c11[0][0])
        end_c11 = time.time()
        print(f"c11 time : {(end_c11 - start_c11):.6f} seconds")
        # vector 计算(c12)
        start_c12 = time.time()
        c12 = aiv_spmm_minibatch(input_features, A12_src_idx, A12_dst_idx, A12_n_nodes, batch_size)
        print(c12[0][0])
        end_c12 = time.time()
        print(f"c12 time : {(end_c12 - start_c12):.6f} seconds")
        # vector 计算(c2)
        start_c2 = time.time()
        c2 = aiv_spmm_minibatch(input_features, A2_src_idx, A2_dst_idx, A2_n_nodes, batch_size)
        print(c2[0][0])
        end_c2 = time.time()
        print(f"c2 time : {(end_c2 - start_c2):.6f} seconds")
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