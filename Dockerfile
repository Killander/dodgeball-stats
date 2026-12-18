# Stage 1: Build static SPA
FROM node:22-alpine AS builder
WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
ARG VITE_VIDEO_BASE_URL=""
ENV VITE_VIDEO_BASE_URL=${VITE_VIDEO_BASE_URL}
RUN npm run build

# Stage 2: Serve static files via lightweight nginx on Cloud Run port 8080
FROM nginx:1.27-alpine AS runner
RUN rm -f /etc/nginx/conf.d/default.conf
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 8080
CMD ["nginx", "-g", "daemon off;"]
