# ============ Build Stage ============
FROM golang:1.25-alpine AS builder

WORKDIR /app

RUN apk add --no-cache git

ARG REF=master
RUN git clone --depth 1 --branch ${REF} https://github.com/Tomlord1122/mcp-searxng-claude-go.git .

RUN go mod download

RUN CGO_ENABLED=0 GOOS=linux go build -a -installsuffix cgo -o mcp-searxng-go .

# ============ Production Stage ============
FROM alpine:3.23 AS prod

RUN apk add -U --no-cache \
        ca-certificates \
        tzdata \
        curl \
        wget

WORKDIR /app

COPY --from=builder /app/mcp-searxng-go .

RUN adduser -D -u 1000 mcpuser
USER mcpuser

ENV SEARXNG_URL=http://searxng:8080

CMD ["./mcp-searxng-go"]

HEALTHCHECK --interval=5m --timeout=3s \
  CMD curl -fsSL "http://localhost:8080/search?q=test&format=json" || exit 1

