# teeth-mask-service

MediaPipe teeth segmentation microservice for Clara smile simulator.

**Endpoint:** `POST /generate-mask`  
**Input:** multipart image (`image` field)  
**Output:** PNG mask (white = teeth, black = keep)

Called by the Clara backend to generate precise teeth masks for Stability AI inpainting.
