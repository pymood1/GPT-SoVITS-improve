# CFM reuse across rolling synthesis boundaries (CPU fixture)

The frozen v5dev synthesis wrapper runs as written except for a test-only 12-frame cap in place of the native 640-frame maximum. With 29 synthetic target frames and 13 reference frames this exercises three rolling chunks, including a shorter final chunk. It uses stock trained CFM weights and all native 32 steps; the actual warmed TTS pilot never sees this shortened cap. The check compares each rolling prompt, chunk CFM output, stitched feature tensor, and final CPU RNG state, and verifies that the rolling prompt actually changes. Two independent candidate requests rule out state carried over from the successful earlier request.

This is a boundary/control test rather than a quality or speed benchmark. It does not establish whole utterance waveform parity, natural-length CUDA behavior, or an RTX 5060 Ti performance estimate. A meaningful GPU result still requires the separate exact PCM and synchronized latency gates.

Result: both candidate requests reused 2,208 original projection results per request. The three chunk outputs and final stitched feature tensor were exact in each request, and the final RNG state matched.
