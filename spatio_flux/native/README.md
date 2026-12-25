# Experimental native spatial operators

Separate C ABI modules configured as reaction, diffusion or sense.
Reaction analytically advances the restricted first-order A-to-B-to-C cascade using
local occupancy of two catalyst types. Diffusion advances the same three
fields on a square, periodic mesh using explicit finite differences with
stability substeps. Sense deposits each catalyst once and calculates a
first-harmonic periodic feedback force, product fraction and conservation
ledger. This is a deliberately different, declared explicit transport
capability from the current general implicit FiPy-backed DiffusionAdvection.
No general SBML support or direct native Tellurium/FiPy integration is claimed.
Each module validates shape, epoch, particle and mass conservation. The compiled
common-barrier plan orders the diffusion and sensing steps and binds all
previous-process inputs before advancing any process. Existing Python
implementations are retained as the reference/general backends.
