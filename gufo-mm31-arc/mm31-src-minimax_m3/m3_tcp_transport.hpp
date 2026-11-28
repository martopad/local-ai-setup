#pragma once
// Minimal 2-box TCP transport for the M3 pipeline, implementing gufo's
// ext::TextTpTransport. Rank 0 listens on bootstrap_port and accepts rank 1;
// rank 1 connects to bootstrap_host:bootstrap_port. One persistent socket
// carries the per-step hidden-state / token handoff (length-prefixed frames).
#include <gufo/ext/text.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

namespace gufo::models::minimax_m3 {

class M3TcpTransport final : public gufo::ext::TextTpTransport {
public:
  static std::shared_ptr<M3TcpTransport> Create(
      const gufo::ext::TextTpTransportOptions& o, std::string* err) {
    auto self = std::make_shared<M3TcpTransport>();
    self->rank_ = o.rank;
    self->world_ = o.world_size;
    self->port_ = o.bootstrap_port;
    self->host_ = o.bootstrap_host;
    int fd = -1;
    if (self->rank_ == 0) {
      fd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0) { *err = "socket() failed"; return nullptr; }
      int on = 1;
      ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
      sockaddr_in a{};
      a.sin_family = AF_INET;
      a.sin_addr.s_addr = INADDR_ANY;
      a.sin_port = htons(static_cast<uint16_t>(self->port_));
      if (::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) < 0) {
        *err = "bind(" + std::to_string(self->port_) + ") failed";
        ::close(fd);
        return nullptr;
      }
      ::listen(fd, 1);
      self->socket_ = ::accept(fd, nullptr, nullptr);
      ::close(fd);
    } else {
      fd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0) { *err = "socket() failed"; return nullptr; }
      sockaddr_in a{};
      a.sin_family = AF_INET;
      a.sin_port = htons(static_cast<uint16_t>(self->port_));
      ::inet_pton(AF_INET, self->host_.empty() ? "127.0.0.1" : self->host_.c_str(), &a.sin_addr);
      if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) < 0) {
        *err = "connect(" + self->host_ + ":" + std::to_string(self->port_) + ") failed";
        ::close(fd);
        return nullptr;
      }
      self->socket_ = fd;
    }
    if (self->socket_ < 0) { *err = "handshake socket failed"; return nullptr; }
    // confirm ranks both ways
    uint32_t me = self->rank_;
    if (!self->SendRaw(&me, 4) || !self->RecvRaw(&me, 4)) { *err = "handshake failed"; return nullptr; }
    return self;
  }

  std::uint32_t rank() const noexcept override { return rank_; }
  std::uint32_t world_size() const noexcept override { return world_; }
  int device_index() const noexcept override { return 0; }
  std::string Describe() const override {
    return "m3/tcp rank=" + std::to_string(rank_) + "/world=" + std::to_string(world_);
  }
  bool BeginOperation(std::uint64_t, std::string*) override { return true; }
  bool EndOperation(std::uint64_t, std::string*) override { return true; }

  bool SendBytes(const void* data, std::size_t bytes, std::string* err) {
    uint64_t len = bytes;
    if (!SendRaw(&len, 8) || !SendRaw(data, bytes)) { if (err) *err = "send failed"; return false; }
    return true;
  }
  bool RecvBytes(void* data, std::size_t bytes, std::string* err) {
    uint64_t len = 0;
    if (!RecvRaw(&len, 8) || len != bytes) { if (err) *err = "recv length mismatch"; return false; }
    if (!RecvRaw(data, bytes)) { if (err) *err = "recv failed"; return false; }
    return true;
  }

public:
  M3TcpTransport() = default;
  bool SendRaw(const void* p, std::size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
      ssize_t w = ::send(socket_, b + off, n - off, MSG_NOSIGNAL);
      if (w <= 0) return false;
      off += static_cast<size_t>(w);
    }
    return true;
  }
  bool RecvRaw(void* p, std::size_t n) {
    uint8_t* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
      ssize_t r = ::recv(socket_, b + off, n - off, 0);
      if (r <= 0) return false;
      off += static_cast<size_t>(r);
    }
    return true;
  }
  uint32_t rank_{0}, world_{1};
  uint32_t port_{18515};
  std::string host_;
  int socket_{-1};
};

}  // namespace gufo::models::minimax_m3
