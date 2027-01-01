#include "provenance.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <random>
#include <sstream>
#include <iomanip>

namespace {

// Minimal JSON string escaping: quote, backslash, and control characters.
std::string json_escape(const std::string &value) {
  std::string out;
  out.reserve(value.size() + 2);
  for (unsigned char c : value) {
    switch (c) {
      case '"':  out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b";  break;
      case '\f': out += "\\f";  break;
      case '\n': out += "\\n";  break;
      case '\r': out += "\\r";  break;
      case '\t': out += "\\t";  break;
      default:
        if (c < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  return out;
}

std::string hex_byte(unsigned char b) {
  static const char *digits = "0123456789abcdef";
  std::string out(2, '0');
  out[0] = digits[b >> 4];
  out[1] = digits[b & 0x0f];
  return out;
}

std::string uuid_v4() {
  std::random_device rd;
  unsigned char bytes[16];
  for (int i = 0; i < 16; ++i) {
    bytes[i] = static_cast<unsigned char>(rd() & 0xff);
  }
  bytes[6] = static_cast<unsigned char>((bytes[6] & 0x0f) | 0x40); // version 4
  bytes[8] = static_cast<unsigned char>((bytes[8] & 0x3f) | 0x80); // variant 10xx

  std::string id;
  id.reserve(36);
  for (int i = 0; i < 16; ++i) {
    if (i == 4 || i == 6 || i == 8 || i == 10) id += '-';
    id += hex_byte(bytes[i]);
  }
  return id;
}

std::string now_iso8601_utc() {
  std::time_t t =
      std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm tm{};
#if defined(_WIN32)
  gmtime_s(&tm, &t);
#else
  gmtime_r(&t, &tm);
#endif
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday, tm.tm_hour,
                tm.tm_min, tm.tm_sec);
  return std::string(buf);
}

} // namespace

ProvenanceInfo provenance_make() {
  ProvenanceInfo info;
  info.provider = TORTOISE_PROVIDER;
  info.provider_url = TORTOISE_PROVIDER_URL;
  info.system = "tortoise.cpp";
  info.version = TORTOISE_VERSION;
  info.created_at = now_iso8601_utc();
  info.id = uuid_v4();
  info.action = "created";
  info.assistive_technology = false;
  return info;
}

std::string provenance_to_json(const ProvenanceInfo &info) {
  std::ostringstream out;
  out << "{\"format\":\"tortoise-provenance/1\""
      << ",\"provider\":\"" << json_escape(info.provider) << "\""
      << ",\"provider_url\":\"" << json_escape(info.provider_url) << "\""
      << ",\"system\":\"" << json_escape(info.system) << "\""
      << ",\"version\":\"" << json_escape(info.version) << "\""
      << ",\"created_at\":\"" << json_escape(info.created_at) << "\""
      << ",\"id\":\"" << json_escape(info.id) << "\""
      << ",\"action\":\"" << json_escape(info.action) << "\""
      << ",\"assistive_technology\":"
      << (info.assistive_technology ? "true" : "false") << "}";
  return out.str();
}
