# Notifier image: a static Go binary on Alpine.
#
# The compile stage runs natively on the build host and cross-compiles with
# GOARCH, so building the arm64 image on an amd64 machine needs no emulated Go
# toolchain. Dependencies are vendored; the build needs no network access.
FROM --platform=$BUILDPLATFORM golang:1.26-alpine AS builder
ARG TARGETOS
ARG TARGETARCH

WORKDIR /src
COPY . .
RUN CGO_ENABLED=0 GOOS=$TARGETOS GOARCH=$TARGETARCH \
    go build -mod=vendor -trimpath -ldflags="-s -w" -o /notifier .

FROM alpine:3.20

# ffmpeg/ffprobe are used only by the optional clip-pinning layer
# (CLIP_PIN_ENABLED=1), which needs an external recorder with a playback API.
RUN apk add --no-cache ca-certificates tzdata ffmpeg

COPY --from=builder /notifier /usr/local/bin/notifier

# No ntfy topic is baked in. On public ntfy.sh the topic name is the
# credential, so NTFY_TOPIC must come from the environment at runtime.
ENV NTFY_BASE_URL=https://ntfy.sh \
    ZONES_PATH=/data/scene/zones.json \
    SSE_URL=http://127.0.0.1:9090/api/detections/stream \
    EVENTS_LISTEN=0.0.0.0:9093

EXPOSE 9093
ENTRYPOINT ["/usr/local/bin/notifier"]
