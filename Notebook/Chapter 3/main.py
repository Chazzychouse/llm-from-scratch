from attention import MultiHeadAttention
import torch

inputs = torch.tensor(
  [[0.43, 0.15, 0.89], # Your     (x^1)
   [0.55, 0.87, 0.66], # journey  (x^2)
   [0.57, 0.85, 0.64], # starts   (x^3)
   [0.22, 0.58, 0.33], # with     (x^4)
   [0.77, 0.25, 0.10], # one      (x^5)
   [0.05, 0.80, 0.55]] # step     (x^6)
)

def get_multi_headed_context_vector(batch_tensor, num_heads=2) -> torch.Tensor:
    batch_size, context_length, d_in = batch_tensor.shape
    d_out = d_in
    mha = MultiHeadAttention(d_in, d_out, context_length, 0.0, num_heads=12)
    return mha(batch_tensor)


def __main__():
    # Using the MultiHeadAttention class, initialize a multi-head attention module that has the same number of
    # attention heads as the smallest GPT-2 model (12 attention heads). Also ensure that you use the respective 
    # input and output embedding sizes similar to GPT-2 (768 dimensions). Note that the smallest GPT-2 model 
    # supports a context length of 1,024 tokens.
    inputs = torch.rand(1024, 768)
    batch = torch.stack((inputs, inputs), dim=0)
    context_vecs = get_multi_headed_context_vector(batch, )
    print(context_vecs)
    print("context_vecs.shape:", context_vecs.shape)


if __name__ == "__main__":
    __main__()