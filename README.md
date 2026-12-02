# Variational Autoencoder with λ-Deformed Evidence Lower Bound (λ-ELBO)

This repository contains the implementation of a variational
autoencoder (VAE) trained with the λ-deformed evidence lower
bound (λ-ELBO), which generalizes the conventional ELBO
through Rényi and Tsallis deformations.

The framework recovers the standard ELBO when λ = 0
and investigates the effect of the deformation parameter
on generative modeling and image reconstruction.

## Publication

**λ-Deformed Evidence Lower Bound (λ-ELBO) Using Rényi
and Tsallis Divergence**

Kaiming Cheng and Jun Zhang

*Geometric Science of Information (GSI 2023)*,
Lecture Notes in Computer Science, vol. 14071,
pp. 186–196, Springer, 2023.

[Read the paper](https://link.springer.com/chapter/10.1007/978-3-031-38271-0_19)

## Citation

If you find this work useful in your research, please cite:

```bibtex
@inproceedings{cheng2023lambda,
  title     = {λ-Deformed Evidence Lower Bound (λ-ELBO)
               Using Rényi and Tsallis Divergence},
  author    = {Cheng, Kaiming and Zhang, Jun},
  booktitle = {Geometric Science of Information},
  pages     = {186--196},
  volume    = {14071},
  series    = {Lecture Notes in Computer Science},
  year      = {2023},
  publisher = {Springer},
  doi       = {10.1007/978-3-031-38271-0_19}
}
```
