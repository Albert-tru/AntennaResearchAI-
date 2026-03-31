FROM node:20-slim AS base

ARG NPM_REGISTRY=https://registry.npmmirror.com
WORKDIR /app

COPY package.json package-lock.json* ./
RUN npm config set registry ${NPM_REGISTRY} \
 && npm install

COPY . .
RUN npm run build

EXPOSE 3000
CMD ["npm", "run", "start"]
