#include "Planner.hpp"
#include <cereal/external/rapidjson/ostreamwrapper.h>
#include <cereal/external/rapidjson/writer.h>
#include <fstream>

namespace fideslib::memory {
void Trace::write(const std::string& name, const std::string& path) const {
    std::ofstream file;
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.open(path);
    rapidjson::OStreamWrapper stream(file);
    rapidjson::Writer<rapidjson::OStreamWrapper> out(stream);
    out.StartObject();
    out.Key("schema"); out.Uint(1);
    out.Key("segment"); out.String(name.data(), name.size());
    out.Key("complete"); out.Bool(true);
    out.Key("budgets_bytes"); out.StartArray();
    for (auto bytes : budgets)
        out.Uint64(bytes);
    out.EndArray();
    if (!workspace.peaks.empty()) {
        out.Key("vram_budget_bytes"); out.Uint64(budget);
        out.Key("safety_margin_bytes"); out.Uint64(margin);
        out.Key("unmanaged_bytes"); out.Uint64(unmanaged);
        out.Key("workspace_peak_bytes"); out.StartArray();
        for (auto bytes : workspace.peaks)
            out.Uint64(bytes);
        out.EndArray();
        out.Key("workspace_allocations"); out.StartArray();
        for (const auto& life : workspace.allocations) {
            out.StartObject();
            out.Key("bytes"); out.Uint64(life.bytes);
            out.Key("begin"); out.Uint64(life.begin);
            out.Key("end");
            if (life.end == SIZE_MAX)
                out.Null();
            else
                out.Uint64(life.end);
            out.Key("slot");
            if (life.slot == SIZE_MAX)
                out.Null();
            else
                out.Uint64(life.slot);
            out.EndObject();
        }
        out.EndArray();
    }
    constexpr const char* kinds[] = { "rotation", "bootstrap", "plaintext", "ciphertext" };
    out.Key("resources"); out.StartArray();
    for (size_t id = 0; id < resources.size(); ++id) {
        const auto& r = resources[id];
        out.StartObject();
        out.Key("id"); out.Uint64(id);
        out.Key("kind"); out.String(kinds[static_cast<int>(r.kind)]);
        out.Key("set"); out.Uint64(r.set);
        out.Key("index"); out.Int(r.index);
        out.Key("bytes"); out.Uint64(r.bytes);
        if (r.producedBytes) {
            out.Key("produced_bytes"); out.Uint64(r.producedBytes);
        }
        out.Key("snapshot"); out.Bool(r.snapshot);
        out.Key("pinned"); out.Bool(r.pinned);
        out.Key("resident"); out.Bool(r.resident);
        if (r.automatic) {
            out.Key("automatic"); out.Bool(true);
            out.Key("late_bound"); out.Bool(r.lateBound);
        }
        out.Key("recency"); out.Uint64(r.recency);
        out.EndObject();
    }
    out.EndArray();
    out.Key("events"); out.StartArray();
    constexpr const char* names[] = { "require", "begin_group", "end_group", "offload", "evict", "prefetch", "release", "produce", "node", "retire" };
    for (const auto& event : events) {
        out.StartObject();
        out.Key("type"); out.String(names[static_cast<int>(event.action)]);
        if (event.action != Action::BeginGroup && event.action != Action::EndGroup) {
            out.Key("id"); out.Uint64(event.id);
        }
        if (event.action == Action::Node) {
            out.Key("operation"); out.String(nodes.at(event.id).c_str());
        }
        if (event.action == Action::Require) {
            out.Key("hit"); out.Bool(event.hit);
        }
        out.EndObject();
    }
    out.EndArray();
    if (executed) {
        out.Key("compiled_transfers"); out.StartArray();
        for (const auto& command : executed->commands) {
            out.StartObject();
            out.Key("after_steps"); out.Uint64(command.marker);
            out.Key("use_step"); out.Uint64(command.use + 1);
            out.Key("evict"); out.StartArray();
            for (auto id : command.victims)
                out.Uint64(id);
            out.EndArray();
            out.Key("load");
            if (command.id == SIZE_MAX)
                out.Null();
            else
                out.Uint64(command.id);
            out.EndObject();
        }
        out.EndArray();
    }
    out.EndObject();
    file.close();
}
} // namespace fideslib::memory
