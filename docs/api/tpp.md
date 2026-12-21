# torchpp.tpp

::: torchpp.tpp
    options:
      filters:
        - "!^_[^_]"
        - "!^(IntensityBasedTPP|DensityBasedTPP)$"

The two model families are listed with the public methods they inherit from `AutoregressiveTPP`.

::: torchpp.tpp.IntensityBasedTPP
    options:
      heading_level: 3
      inherited_members:
        - sample
        - loss
        - likelihood
        - set_objective
        - objective
        - likelihood_objective

::: torchpp.tpp.DensityBasedTPP
    options:
      heading_level: 3
      inherited_members:
        - sample
        - loss
        - likelihood
        - set_objective
        - objective
        - likelihood_objective
