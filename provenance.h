// Provenance metadata for generated audio (SB 1000 / CATA, §22757.3(a)).
// Latent disclosure embedded in the output WAV as a custom "TORT" RIFF chunk.
// Intentionally contains only the §22757.3(a)(1) fields: provider, system
// name/version, creation time, unique ID, and created/altered. Never include
// the prompt, voice file, seed, or anything identifying the end user.

#pragma once

#include <string>

#ifndef TORTOISE_VERSION
#define TORTOISE_VERSION "0.1.0+unknown"
#endif

// Distributor identity for the provenance mark. Set at build time via the
// CMake options TORTOISE_PROVIDER_NAME / TORTOISE_PROVIDER_URL. The
// provider is whoever distributes this build of the system -- not the
// end user running it -- so redistributors must change these before
// distributing. They are deliberately not a runtime flag.
#ifndef TORTOISE_PROVIDER
#define TORTOISE_PROVIDER "John Balis (balisujohn)"
#endif
#ifndef TORTOISE_PROVIDER_URL
#define TORTOISE_PROVIDER_URL "https://github.com/balisujohn"
#endif

struct ProvenanceInfo {
  std::string provider;             // e.g. "John Balis (balisujohn)"
  std::string provider_url;         // e.g. "https://github.com/balisujohn"
  std::string system;               // e.g. "tortoise.cpp"
  std::string version;              // TORTOISE_VERSION, e.g. "0.1.0+81110c2"
  std::string created_at;           // UTC ISO-8601, e.g. "2026-12-30T14:27:00Z"
  std::string id;                   // UUIDv4, random per output file
  std::string action;               // "created" (this binary has no edit path)
  bool assistive_technology;        // false: not designed primarily for that
};

// Fill in all fields with current values. The ID comes from a fresh
// std::random_device, never from the (user-seeded) generation RNG.
ProvenanceInfo provenance_make();

// Serialize to the JSON stored in the TORT chunk. Only the fields above
// are emitted; any extra data is never written.
std::string provenance_to_json(const ProvenanceInfo &info);
