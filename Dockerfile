FROM node:22-bookworm-slim

WORKDIR /app

# Install g++ and OpenMP runtime to compile tensor_engine.cpp natively for this host CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libgomp1 \
  && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json* ./
RUN npm ci

COPY . .

# Build Linux shared tensor engine (enable -mavx2 on x86_64, portable flags on ARM64)
RUN ARCH_FLAGS=""; \
    if [ "$(uname -m)" = "x86_64" ]; then ARCH_FLAGS="-mavx2 -mfma"; fi; \
    g++ -O3 -fopenmp $ARCH_FLAGS -shared -fPIC tensor_engine.cpp -o liboshpyt_engine_avx2.so

ENV NODE_ENV=production
ENV HOST=0.0.0.0
ENV PORT=3100

EXPOSE 3100

# Persist checkpoints and created media/apps in mounted volumes if desired
VOLUME ["/app/models", "/app/generated"]

CMD ["node", "node_modules/tsx/dist/cli.mjs", "oshpyt_ide/server.ts"]
