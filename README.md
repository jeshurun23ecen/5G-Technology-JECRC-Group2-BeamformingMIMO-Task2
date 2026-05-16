This project implemented three beamforming strategies for a 5G
Massive MIMO system with 64 antennas in MATLAB.

Task A showed that a DNN can learn to predict optimal beam
directions from channel measurements, providing a fast
alternative to exhaustive search once training is complete.

Task B confirmed through simulation that both AI codebook
search and conventional MRT beamforming significantly
outperform random beamforming. The performance gap grows
larger at higher SNR, showing the importance of channel-aware
beam selection in high-quality link conditions.

Task C demonstrated that a Q-learning agent can develop an
adaptive beam-switching policy for mobile users, improving
its decisions over 300 training episodes without requiring
any explicit model of how the channel changes.
MIMO5gBeamforming.m is the main file containing the codebase which was in conjunction with Mathworks library for 5g connectivity
and AI- assistance for report generation and code debugging.

**All mathematical formulas were taken from -Dahlman/Schofield, Mathworks Whitepaper 5G New Radio Design with MATLAB & Sallivahan for DSP concepts**

