# Soft p-enrichment: where to raise the order, by gradient

<span class="tutorial-tag">FEM</span> [:material-download: `soft_enrichment_l_shape.py`](soft_enrichment_l_shape.py){ .tutorial-download download="soft_enrichment_l_shape.py" }

Where should a finite-element solution raise its order? The greedy answer marks the nodes with the largest error
estimate, round by round. Here every node gets a continuous weight instead, so the energy is a smooth function of
where the order is raised, and a gradient method optimises the choice under a budget. The problem is the L-shape of
the [adaptivity tutorial](adaptive-l-shape.md).

![The weights of the 203 nodes of the coarse L-shaped mesh over 300 projected-gradient iterations for a budget of 52 enriched nodes (left, white to dark blue), and at the end the nodes the greedy enrich loop chose (orange) with the thresholded optimum as rings (right).](soft_enrichment_l_shape.gif)

Left: the weights $w_i$ during the optimisation for a budget of 52 nodes. Right: the nodes the greedy loop chose
(orange) and the thresholded optimum (rings).

## The problem

$-\Delta u=f$ on the L-shape, $u=0$ on the boundary. Each node's cover coefficients get a diagonal penalty

$$A_w = A + \operatorname{diag}(p), \qquad p_k = A_{kk}\Bigl(\frac{1}{g_i} - 1\Bigr), \qquad g_i = w_{\min} + (1 - w_{\min})\,w_i ,$$

so $w_i=1$ is the full cover space and $w_i\to0$ plain P1 at that node. The Ritz energy
$\Pi(w)=\tfrac12u^\top Au-b^\top u$ with $u=u(w)$, whose excess over the exact value is half the squared energy error,
is then minimised under the budget

$$\min_{w\in[0,1]^N}\ \Pi(w)\qquad\text{subject to}\qquad \sum_i w_i = k .$$

At $w=0$ its gradient is the diagonal hierarchical estimate of Bank & Smith (*SIAM J. Numer. Anal.* 30, 1993),
$\partial\Pi/\partial w_i=-(1-w_{\min})\sum_{k\in i}r_k^2/A_{kk}$, which the script checks.

## The jNO code

The weights enter the assembled system on one sparsity pattern, so one compiled solve serves every $w$, and
`jax.grad` of $\Pi$ goes through the linear solve. The optimiser is projected gradient onto the budget.

## Result

Energy error $\Pi-\Pi_\text{ref}$ on the 203-node mesh, at the enriched-node counts of the greedy loop's rounds:

| enriched nodes $k$ | greedy `enrich` | budgeted optimum | uniform P1, same unknowns |
|---:|---:|---:|---:|
| 20 | 1.84e-3 | 1.62e-3 | 4.63e-3 |
| 38 | 1.07e-3 | 8.56e-4 | 4.03e-3 |
| 52 | 5.78e-4 | 4.97e-4 | 3.70e-3 |
| 63 | 3.80e-4 | 3.42e-4 | 3.46e-3 |
| 74 | 2.80e-4 | 2.47e-4 | 3.22e-3 |

The optimum beats greedy marking by 10–20 % at every budget, and from three random starts it lands within 0.3 % of
the same value. A one-shot ranking by the gradient at $w=0$ is worse than greedy: the gain comes from the coupling
between neighbouring covers, which the gradient at $w=0$ cannot see.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/meshes-solvers/soft_enrichment_l_shape.py:code"
    ```
