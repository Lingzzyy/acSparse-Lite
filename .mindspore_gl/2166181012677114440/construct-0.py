
def construct(
    self,
    x,
    src_idx,
    dst_idx,
    n_nodes,
    n_edges,
    UNUSED_0=None,
    UNUSED_1=None,
    UNUSED_2=None,
    UNUSED_3=None,
    UNUSED_4=None
):
    SCATTER_ADD = ms.ops.TensorScatterAdd()
    SCATTER_MAX = ms.ops.TensorScatterMax()
    SCATTER_MIN = ms.ops.TensorScatterMin()
    GATHER = ms.ops.Gather()
    ZEROS = ms.ops.Zeros()
    FILL = ms.ops.Fill()
    MASKED_FILL = ms.ops.MaskedFill()
    IS_INF = ms.ops.IsInf()
    SHAPE = ms.ops.Shape()
    RESHAPE = ms.ops.Reshape()
    scatter_src_idx = RESHAPE(src_idx, (SHAPE(src_idx)[0], 1))
    scatter_dst_idx = RESHAPE(dst_idx, (SHAPE(dst_idx)[0], 1))
    """
    \u6784\u9020\u56fe\u805a\u5408\u7684\u524d\u5411\u8ba1\u7b97\u6d41\u7a0b\u3002

    Args:
        x (Tensor): \u8f93\u5165\u8282\u70b9\u7279\u5f81\uff0c\u5f62\u72b6\u4e3a (num_nodes, embedding_dim)\u3002
        g (Graph): \u56fe\u5bf9\u8c61\uff0c\u7528\u4e8e\u805a\u5408\u3002

    Returns:
        Tensor: \u805a\u5408\u540e\u7684\u8282\u70b9\u7279\u5f81\uff0c\u5f62\u72b6\u4e3a (num_nodes, embedding_dim)\u3002
    """
    x = ms.ops.Squeeze()(x)
    x, = [x]
    SCATTER_INPUT_SNAPSHOT1 = GATHER(x, src_idx, 0)
    x = SCATTER_ADD(
        ZEROS((n_nodes,) + SHAPE(SCATTER_INPUT_SNAPSHOT1)[1:], SCATTER_INPUT_SNAPSHOT1.dtype),
        scatter_dst_idx,
        SCATTER_INPUT_SNAPSHOT1
    )
    return x
