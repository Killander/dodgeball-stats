# Stage 1: Build Vite React SPA
FROM node:22-alpine AS builder
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
ARG VITE_VIDEO_BASE_URL=""
ENV VITE_VIDEO_BASE_URL=${VITE_VIDEO_BASE_URL}
RUN npm run build

# Stage 2: Lightweight Node runtime serving dist/ + /api/submissions
FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production

COPY package.json package-lock.json ./
RUN npm ci --omit=dev

COPY --from=builder /app/dist ./dist
COPY server ./server

EXPOSE 8080
CMD ["node", "server/index.mjs"]
