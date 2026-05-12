# ============ Build Stage ============
FROM golang:1.25-alpine AS builder

WORKDIR /app

COPY go.mod go.sum* ./

RUN go mod download

COPY *.go ./

RUN CGO_ENABLED=0 GOOS=linux go build -a -installsuffix cgo -o mcp-searxng-go .

# ============ Release Stage ============
FROM alpine:latest AS release

RUN apk update && apk upgrade && apk add --no-cache ca-certificates

WORKDIR /app

COPY --from=builder /app/mcp-searxng-go .

RUN adduser -D -u 1000 mcpuser
USER mcpuser

ENTRYPOINT ["./mcp-searxng-go"]