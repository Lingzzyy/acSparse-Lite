import math
import numpy as np
import torch
from sgt_cpp import preprocess_extension
import time
import os

# 定义保存函数
def save_tensor_to_binary(tensor, filename):
    tensor.numpy().tofile(filename)

def get_length_distribution(node_pointer):
    # 计算每行的非零元素个数
    row_lengths = node_pointer[1:] - node_pointer[:-1]

    # 统计每种行长度的行数
    counts = torch.bincount(row_lengths).cpu().numpy()

    # 总行数
    num_rows = node_pointer.size(0) - 1

    # 计算累计百分比
    cumulative_percentage = np.cumsum(counts) / num_rows

    # 将行长度的行数和累计百分比合并成一个tensor
    row_length_data = torch.tensor(
        np.column_stack((np.arange(len(counts)), counts, cumulative_percentage)),
        dtype=torch.float32
    )
    
    # # 输出文件路径
    # output_dir = f'./data_distribution/{dataset_name}'
    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)
    
    # output_file = os.path.join(output_dir, f'{dataset_name}_row_length_distribution.pt')
    
    # # 将结果保存到文件
    # torch.save(row_length_data, output_file)
    
    # print(f"结果已保存到 {output_file}")

    return row_length_data

def get_length_dict(row_length_distribution):
    # 初始化一个空字典
    row_length_dict = {}
    
    # 生成从0.5到1.0的百分比范围
    percentage_range = [round(0.5 + 0.005 * j, 3) for j in range(101)]  # [0.5, 0.505, ..., 1.0]
    
    # 遍历累计百分比和对应的行长度
    previous_row_length = None  # 用于记录前一个百分比的行长度
    
    for i in range(len(row_length_distribution)):
        # 获取当前行的累计百分比和行长度
        cumulative_percentage = row_length_distribution[i][2].item()
        row_length = row_length_distribution[i][0].item()
        
        # 找到接近的百分比
        closest_percentage = min(percentage_range, key=lambda x: abs(x - cumulative_percentage))
        
        # 更新字典中的行长度，如果该百分比已经存在，选择较大的行长度
        row_length_dict[closest_percentage] = max(row_length_dict.get(closest_percentage, 0), row_length)
        
        # 更新前一个行长度
        previous_row_length = row_length_dict[closest_percentage]
    
    # 补充没有对应行长度的百分比，使用上一个百分比的行长度
    last_value = None  # 用于跟踪上一个已设置的百分比行长度
    for percentage in percentage_range:
        if percentage not in row_length_dict:
            # 将当前百分比设置为上一个百分比的行长度
            row_length_dict[percentage] = last_value
        else:
            # 更新上一个已设置的行长度
            last_value = row_length_dict[percentage]
    # print("row_length_dict :", row_length_dict)
    
    return row_length_dict

def get_split_threshold(sp_matrix_row_num,sp_matrix_col_num, sp_matrix_nnz, row_length_dict):
    sp_matrix_size = sp_matrix_row_num * sp_matrix_col_num
    sparsity = sp_matrix_nnz / sp_matrix_size
    split_percentage = 0.0
    split_threshold = 0
    print("sparsity : ",sparsity)
    if(sparsity < 0.0001):# ogbn-arxiv
        if(sp_matrix_row_num < 65536):
            split_percentage = 0.7
        elif(sp_matrix_row_num < 131072):
            split_percentage = 0.8
        elif(sp_matrix_row_num < 262144):
            split_percentage = 0.9
        elif(sp_matrix_row_num < 524288):
            split_percentage = 0.95
        elif(sp_matrix_row_num < 1048576):
            split_percentage = 0.98
        else:
            split_percentage = 0.985
    if(sparsity < 0.001):# amazon-product
        if(sp_matrix_row_num < 65536):
            split_percentage = 0.65
        elif(sp_matrix_row_num < 131072):
            split_percentage = 0.75
        elif(sp_matrix_row_num < 262144):
            split_percentage = 0.85
        elif(sp_matrix_row_num < 524288):
            split_percentage = 0.9
        elif(sp_matrix_row_num < 1048576):
            split_percentage = 0.95
        else:
            split_percentage = 0.98
    if(sparsity < 0.01):# cora, reddit
        if(sp_matrix_row_num < 65536):
            split_percentage = 0.5
        elif(sp_matrix_row_num < 131072):
            split_percentage = 0.6
        elif(sp_matrix_row_num < 262144):
            split_percentage = 0.7
        elif(sp_matrix_row_num < 524288):
            split_percentage = 0.8
        elif(sp_matrix_row_num < 1048576):
            split_percentage = 0.9
        else:
            split_percentage = 0.96
    split_threshold = row_length_dict[split_percentage]

    return split_threshold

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

def main():
    # 定义输入张量
    # dataset_name = 'amazon-products'
    # 'cora', 'flickr', 'ogbn-arxiv', 'reddit', 'yelp', 'amazon-products', 'ogbn-products', 'wiki-RfA', 'higgs-twitter', 
    # 'olafu','mip1','dawson5','mycielskian15','mycielskian17','nd12k','human_gene1','pattern1',
    for dataset_name in ['dawson5', ]:
        reorder_csr_file = f'./data_reorder_csr/{dataset_name}'
        if os.path.exists(reorder_csr_file):
            nodePointer_np = np.fromfile(f'./data_reorder_csr/{dataset_name}/{dataset_name}_csr_crow_indices.bin', dtype=np.int64)  # CSR格式中的行指针，表示每个节点的起始边位置
            edgeList_np =  np.fromfile(f'./data_reorder_csr/{dataset_name}/{dataset_name}_csr_col_indices.bin', dtype=np.int64)  # 图中节点的边列表
        else:
            nodePointer_np = np.fromfile(f'./data_csr/{dataset_name}/{dataset_name}_csr_crow_indices.bin', dtype=np.int64)  # CSR格式中的行指针，表示每个节点的起始边位置
            edgeList_np =  np.fromfile(f'./data_csr/{dataset_name}/{dataset_name}_csr_col_indices.bin', dtype=np.int64)  # 图中节点的边列表
        
        # nodePointer_np = np.fromfile(f'./data_csr/{dataset_name}/{dataset_name}_csr_crow_indices.bin', dtype=np.int64)  # CSR格式中的行指针，表示每个节点的起始边位置
        # edgeList_np =  np.fromfile(f'./data_csr/{dataset_name}/{dataset_name}_csr_col_indices.bin', dtype=np.int64)  # 图中节点的边列表
        
        print("dataset: ", dataset_name)
        node_pointer = torch.from_numpy(nodePointer_np).to(torch.int32)  # 节点指针张量
        # print(node_pointer[:10])
        print("node_pointer size: ", node_pointer.size(0))
        edge_list = torch.from_numpy(edgeList_np).to(torch.int32)        # 边列表张量
        # print(edge_list[:10])
        print("edge_list size: ", edge_list.size(0))
        
        print("------------------------------data load------------------------------ ")
        
        num_nodes = len(node_pointer) - 1
        num_edges = len(edge_list)
        average_row_length = math.ceil(num_edges / num_nodes)
        # 计算行长度分布
        # distribution_file = f'./data_distribution/{dataset_name}/{dataset_name}_row_length_distribution.pt'
        # if(os.path.exists(distribution_file)):
        #     row_length_distribution = torch.load(distribution_file)
        # else:
        # col_length_distribution = get_length_distribution(node_pointer)
        # # print("col_length_distribution :", col_length_distribution)
        # # 计算行长度分布
        # col_length_dict = get_length_dict(col_length_distribution)
        # # 计算分解阈值
        # col_split_threshold = int(get_split_threshold(num_nodes, num_nodes, num_edges, col_length_dict))
        
        # 定义输出张量占位符
        A1_edgeList_tensor = torch.empty(0, dtype=torch.int32)
        A1_nodePointer_tensor = torch.empty(0, dtype=torch.int32)
        A1_origin_col_index = torch.empty(0, dtype=torch.int32)
        A2_edgeList_tensor = torch.empty(0, dtype=torch.int32)
        A2_nodePointer_tensor = torch.empty(0, dtype=torch.int32)
        A2_origin_col_index = torch.empty(0, dtype=torch.int32)

        col_split_threshold = math.ceil(0*average_row_length)
        row_split_threshold = col_split_threshold

        print("col_split_threshold :", col_split_threshold)
        print("row_split_threshold :", row_split_threshold)

        block_size_w = 32
        # block_size_h = get_block_h(A11_num_rows)
        block_size_h = 8192

        print("block_size_h :", block_size_h)

        # 调用函数
        start_time = time.time()
        preprocess_extension.preprocess_split_col_symmetry(
            edge_list,
            node_pointer,
            col_split_threshold,
            A1_edgeList_tensor,
            A1_nodePointer_tensor,
            A1_origin_col_index,
            A2_edgeList_tensor,
            A2_nodePointer_tensor,
            A2_origin_col_index
        )
        end_time = time.time()
        elapsed_time = end_time - start_time

        # 输出结果
        print("A1_edgeList:", A1_edgeList_tensor)
        print("A1_edgeList:", A1_edgeList_tensor.numpy())
        print("A1_nodePointer:", A1_nodePointer_tensor)
        print("A1_origin_col_index:", A1_origin_col_index)
        print("A1_num_cols:", A1_origin_col_index.size(0))
        print("A1_num_edges:", A1_edgeList_tensor.size(0))
        
        print("A2_edgeList:", A2_edgeList_tensor)
        print("A2_nodePointer:", A2_nodePointer_tensor)
        print("A2_origin_col_index:", A2_origin_col_index)
        print("A2_num_cols:", A2_origin_col_index.size(0))
        print("A2_num_edges:", A2_edgeList_tensor.size(0))
        
        print(f"Col preprocess function execution time: {elapsed_time:.6f} seconds")
        
        A11_edgeList_tensor = torch.empty(0, dtype=torch.int32)
        A11_nodePointer_tensor = torch.empty(0, dtype=torch.int32)
        A11_origin_row_index = torch.empty(0, dtype=torch.int32)
        A12_edgeList_tensor = torch.empty(0, dtype=torch.int32)
        A12_nodePointer_tensor = torch.empty(0, dtype=torch.int32)
        A12_origin_row_index = torch.empty(0, dtype=torch.int32)
        
        # row_length_distribution = get_length_distribution(A1_nodePointer_tensor)
        # print("row_length_distribution :", row_length_distribution)
        # 计算行长度分布
        # row_length_dict = get_length_dict(row_length_distribution)
        # 计算分解阈值
        A1_num_rows = A1_nodePointer_tensor.size(0) - 1
        A1_num_cols = A1_origin_col_index.size(0)
        A1_num_nnz = A1_edgeList_tensor.size(0)
        A1_sparsity = A1_num_nnz/(A1_num_rows * A1_num_cols)
        # if(A1_sparsity < 0.001):
        #     row_split_threshold = int(get_split_threshold(A1_num_rows, A1_num_cols, A1_num_nnz, row_length_dict))
        # else:
        #     row_split_threshold = col_split_threshold

        # row_split_threshold = col_split_threshold
        # 调用函数
        start_time = time.time()
        preprocess_extension.preprocess_split_row(
            A1_edgeList_tensor,
            A1_nodePointer_tensor,
            row_split_threshold,
            A11_edgeList_tensor,
            A11_nodePointer_tensor,
            A11_origin_row_index,
            A12_edgeList_tensor,
            A12_nodePointer_tensor,
            A12_origin_row_index
        )
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print("A11_edgeList:", A11_edgeList_tensor)
        print("A11_nodePointer:", A11_nodePointer_tensor)
        print("A11_nodePointer Size:", A11_nodePointer_tensor.size(0))
        print("A11_origin_row_index:", A11_origin_row_index)
        print("A11_num_rows:", A11_origin_row_index.size(0))
        print("A11_num_edges:", A11_edgeList_tensor.size(0))
        
        print("A12_edgeList:", A12_edgeList_tensor)
        print("A12_nodePointer:", A12_nodePointer_tensor)
        print("A12_origin_row_index:", A12_origin_row_index)
        print("A12_num_rows:", A12_origin_row_index.size(0))
        print("A12_num_edges:", A12_edgeList_tensor.size(0))
        
        print(f"Row preprocess function execution time: {elapsed_time:.6f} seconds")
        
        A11_num_rows = A11_origin_row_index.size(0)
        A11_num_cols = A1_origin_col_index.size(0)



        # 输出张量（初始化为空张量）
        A11_block_partition = torch.zeros(math.ceil(A11_num_rows / block_size_h), dtype=torch.int32)
        A11_edge_to_column = torch.zeros(A11_edgeList_tensor.size(0), dtype=torch.int32)
        A11_edge_to_row = torch.zeros(A11_edgeList_tensor.size(0), dtype=torch.int32)

        # 计时开始
        start_time = time.time()
        # 调用 preprocess_extension 中的 preprocess 函数
        preprocess_extension.preprocess(
            A11_edgeList_tensor,
            A11_nodePointer_tensor,
            A11_num_rows,
            block_size_h,
            block_size_w,
            A11_block_partition,
            A11_edge_to_column,
            A11_edge_to_row
        )
        end_time = time.time()
        elapsed_time = end_time - start_time

        print("Block Partition:", A11_block_partition)
        print("Window Size:", A11_block_partition.size(0))
        print("Block Sum:", A11_block_partition.sum(0))
        print("Cube size:", A11_block_partition.sum(0) * block_size_h * block_size_w)
        print("Cube size(GB):", (2 * A11_block_partition.sum(0) * block_size_h * block_size_w)/(1024*1024*1024))
        print("Edge to Column:", A11_edge_to_column)
        print("Edge to Row:", A11_edge_to_row)
        print(f"SGT preprocess function execution time: {elapsed_time:.6f} seconds")
        
        save_dir = f"../data_save/{dataset_name}/"  # 替换为你的保存路径
        sub_dir_oringin = os.path.join(save_dir, "origin") # 子目录原始数据集
        sub_dir_A11 = os.path.join(save_dir, "A11")  # 子目录 A11
        sub_dir_A12 = os.path.join(save_dir, "A12")  # 子目录 A12
        sub_dir_A2 = os.path.join(save_dir, "A2")  # 子目录 A2
        sub_dir_A1 = os.path.join(save_dir, "A1")  # 子目录 A1
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(sub_dir_oringin, exist_ok=True)
        os.makedirs(sub_dir_A11, exist_ok=True)
        os.makedirs(sub_dir_A12, exist_ok=True)
        os.makedirs(sub_dir_A2, exist_ok=True)
        os.makedirs(sub_dir_A1, exist_ok=True)
        
        save_tensor_to_binary(node_pointer, f"{sub_dir_oringin}/A_nodePointer_tensor.bin")
        save_tensor_to_binary(edge_list, f"{sub_dir_oringin}/A_edgeList_tensor.bin")
        
        save_tensor_to_binary(A1_origin_col_index, f"{sub_dir_A1}/A1_origin_col_index.bin")

        save_tensor_to_binary(A2_edgeList_tensor, f"{sub_dir_A2}/A2_edgeList_tensor.bin")
        save_tensor_to_binary(A2_nodePointer_tensor, f"{sub_dir_A2}/A2_nodePointer_tensor.bin")
        save_tensor_to_binary(A2_origin_col_index, f"{sub_dir_A2}/A2_origin_col_index.bin")
        
        save_tensor_to_binary(A12_edgeList_tensor, f"{sub_dir_A12}/A12_edgeList_tensor.bin")
        save_tensor_to_binary(A12_nodePointer_tensor, f"{sub_dir_A12}/A12_nodePointer_tensor.bin")
        save_tensor_to_binary(A12_origin_row_index, f"{sub_dir_A12}/A12_origin_row_index.bin")
        
        save_tensor_to_binary(A11_edgeList_tensor, f"{sub_dir_A11}/A11_edgeList_tensor.bin")
        save_tensor_to_binary(A11_nodePointer_tensor, f"{sub_dir_A11}/A11_nodePointer_tensor.bin")
        save_tensor_to_binary(A11_origin_row_index, f"{sub_dir_A11}/A11_origin_row_index.bin")
        save_tensor_to_binary(A11_block_partition, f"{sub_dir_A11}/A11_block_partition.bin")
        save_tensor_to_binary(A11_edge_to_column, f"{sub_dir_A11}/A11_edge_to_column.bin")
        save_tensor_to_binary(A11_edge_to_row, f"{sub_dir_A11}/A11_edge_to_row.bin")
        
        # 显式删除张量并释放缓存
        del node_pointer, edge_list, A1_edgeList_tensor, A1_nodePointer_tensor, A1_origin_col_index
        del A2_edgeList_tensor, A2_nodePointer_tensor, A2_origin_col_index
        del A11_edgeList_tensor, A11_nodePointer_tensor, A11_origin_row_index
        del A12_edgeList_tensor, A12_nodePointer_tensor, A12_origin_row_index
        del A11_block_partition, A11_edge_to_column, A11_edge_to_row
        print("\n\n\n")

# 执行主函数
if __name__ == "__main__":
    main()