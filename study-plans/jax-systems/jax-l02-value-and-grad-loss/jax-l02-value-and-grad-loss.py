import jax
import jax.numpy as jnp

def logistic_value_and_grad(params: dict, x: jax.Array, y: jax.Array, l2: float) -> dict:
    """
    Returns a dict with the float32 scalar loss and a grads dict with keys w and b.
    """
    def loss_fn(params):
        w = params['w']
        b = params['b']
        #Compute logits 
        z = x @ w + b
        # Numerically stable logistic loss 
        data_loss = jnp.mean(jax.nn.softplus(z) - y * z)
        reg_loss = (l2 / 2.0) * jnp.sum( w**2)
        

        return data_loss + reg_loss
        
    loss, grads = jax.value_and_grad(loss_fn)(params)

    return {
        "loss" : loss.astype(jnp.float32), 
        "grads" : {
            "w" : grads['w'].astype(jnp.float32),
            "b" : grads["b"].astype(jnp.float32)
        }
    }
