import AppKit
import SwiftUI

/// Live floating side panel that streams the model's thinking traces and recent actions.
/// Owned by this process, so ScreenCaptureKit automatically excludes it from screenshots
/// (the VLM never sees its own thinking drawer).
@MainActor final class DebugTraceStore: ObservableObject {
    static let shared = DebugTraceStore()

    struct Entry: Identifiable {
        let id: Int
        var thought: String
        var action: String
        var timing: String
    }

    @Published var entries: [Entry] = []
    @Published var liveTurn: Int = 0
    @Published var liveThought: String = ""
    @Published var liveActive: Bool = false
    @Published var passThrough: Bool = false
    @Published var telemetry: String = ""

    func resetTurn(_ turn: Int) {
        liveTurn = turn
        liveThought = ""
        liveActive = true
    }

    func appendThought(_ delta: String) {
        liveActive = true
        liveThought += delta
    }

    func finishTurn(_ rec: [String: Any]) {
        let n = (rec["n"] as? Int) ?? liveTurn
        let act = (rec["text"] as? String) ?? ""
        let thought = ((rec["thought"] as? String) ?? liveThought).trimmingCharacters(in: .whitespacesAndNewlines)
        let p = (rec["p"] as? Double) ?? 0
        let first = (rec["first"] as? Double) ?? 0
        let end = (rec["end"] as? Double) ?? 0
        let ttft = first > p ? Int((first - p).rounded()) : 0
        let total = end > p ? Int((end - p).rounded()) : 0
        let tokS = (rec["tok_s"] as? Double) ?? 0
        let promptTok = (rec["prompt_tokens"] as? Int) ?? 0
        let cachedTok = (rec["cached_tokens"] as? Int) ?? 0
        let modelName = ((rec["model"] as? String) ?? "").split(separator: "/").last.map(String.init) ?? ""
        var parts: [String] = []
        if !modelName.isEmpty { parts.append(modelName) }
        if ttft > 0 { parts.append(ttft >= 1000 ? String(format: "%.1fs TTFT", Double(ttft) / 1000.0) : "\(ttft)ms TTFT") }
        if tokS > 0 { parts.append(String(format: "%.0f tok/s", tokS)) }
        if promptTok > 0 && cachedTok > 0 { parts.append("\(cachedTok * 100 / promptTok)% cached") }
        if !parts.isEmpty { telemetry = parts.joined(separator: " · ") }
        var timing = "TTFT \(ttft)ms · total \(total)ms"
        if tokS > 0 { timing += String(format: " · %.0f t/s", tokS) }
        entries.append(Entry(id: n, thought: thought, action: act, timing: timing))
        if entries.count > 30 { entries.removeFirst(entries.count - 30) }
        liveThought = ""
        liveActive = false
    }

    func clear() {
        entries.removeAll()
        liveThought = ""
        liveActive = false
        telemetry = ""
    }
}

struct DebugDrawerView: View {
    @ObservedObject var store: DebugTraceStore
    var onClose: () -> Void

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Circle().fill(Color(red: 1.0, green: 0.353, blue: 0.212)).frame(width: 8, height: 8)
                Text("FlashCUA Thinking")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(.white.opacity(0.92))
                if store.passThrough {
                    Text("click-through")
                        .font(.system(size: 10, weight: .medium))
                        .foregroundStyle(Color(red: 1.0, green: 0.65, blue: 0.4))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color(red: 1.0, green: 0.353, blue: 0.212).opacity(0.18)))
                }
                Spacer()
                Button("Clear") { store.clear() }
                    .buttonStyle(.plain)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.white.opacity(0.6))
                Button(action: onClose) {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.white.opacity(0.65))
                        .frame(width: 20, height: 20)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .background(Color.white.opacity(0.05))

            if !store.telemetry.isEmpty {
                HStack(spacing: 6) {
                    Text(store.telemetry)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(Color(red: 0.62, green: 0.85, blue: 1.0))
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(Color.white.opacity(0.03))
            }

            Divider().overlay(Color.white.opacity(0.1))

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        if store.entries.isEmpty && store.liveThought.isEmpty {
                            Text("Thinking traces will stream here live when the model runs.")
                                .font(.system(size: 12))
                                .foregroundStyle(.white.opacity(0.45))
                                .padding(.top, 12)
                        }
                        ForEach(store.entries) { e in
                            VStack(alignment: .leading, spacing: 4) {
                                HStack {
                                    Text("Turn \(e.id)")
                                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(Color(red: 0.55, green: 0.78, blue: 1.0))
                                    Spacer()
                                    Text(e.timing)
                                        .font(.system(size: 10, design: .monospaced))
                                        .foregroundStyle(.white.opacity(0.45))
                                }
                                if !e.thought.isEmpty {
                                    Text(e.thought)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(.white.opacity(0.75))
                                        .textSelection(.enabled)
                                }
                                Text(e.action)
                                    .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                    .foregroundStyle(Color(red: 0.52, green: 0.90, blue: 0.65))
                                    .textSelection(.enabled)
                            }
                            .padding(9)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color.white.opacity(0.05)))
                            .id(e.id)
                        }
                        if store.liveActive || !store.liveThought.isEmpty {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(store.liveThought.isEmpty ? "Turn \(store.liveTurn) · reading screen…" : "Turn \(store.liveTurn) · thinking…")
                                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                                    .foregroundStyle(Color(red: 1.0, green: 0.62, blue: 0.35))
                                if !store.liveThought.isEmpty {
                                    Text(store.liveThought)
                                        .font(.system(size: 11.5))
                                        .foregroundStyle(.white.opacity(0.88))
                                        .textSelection(.enabled)
                                }
                            }
                            .padding(9)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(Color(red: 1.0, green: 0.353, blue: 0.212).opacity(0.12)))
                            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Color(red: 1.0, green: 0.353, blue: 0.212).opacity(0.35), lineWidth: 1))
                            .id("live")
                        }
                    }
                    .padding(10)
                }
                .onChange(of: store.liveActive) { _, active in
                    if active { proxy.scrollTo("live", anchor: .bottom) }
                }
                .onChange(of: store.liveThought) { _, _ in
                    proxy.scrollTo("live", anchor: .bottom)
                }
                .onChange(of: store.entries.count) { _, _ in
                    if let last = store.entries.last { proxy.scrollTo(last.id, anchor: .bottom) }
                }
            }
        }
        .frame(width: 340, height: 480)
        .background(RoundedRectangle(cornerRadius: 16, style: .continuous).fill(Color(red: 0.08, green: 0.09, blue: 0.12).opacity(0.88)))
        .overlay(RoundedRectangle(cornerRadius: 16, style: .continuous).strokeBorder(Color.white.opacity(0.14), lineWidth: 1))
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .opacity(store.passThrough ? 0.78 : 1.0)
        .animation(.easeOut(duration: 0.15), value: store.passThrough)
        .environment(\.colorScheme, .dark)
    }
}

@MainActor final class DebugDrawer {
    static let shared = DebugDrawer()
    private var panel: NSPanel?

    var isVisible: Bool { panel?.isVisible == true }

    /// Make the drawer click-through while the agent is acting so clicks underneath it
    /// (e.g. buttons on the right edge of the screen) pass straight through to the target app.
    func setPassThrough(_ on: Bool) {
        DebugTraceStore.shared.passThrough = on
        panel?.ignoresMouseEvents = on
    }

    func toggle() {
        if isVisible { hide() } else { show() }
    }

    func show() {
        if panel == nil {
            let p = NSPanel(
                contentRect: NSRect(x: 0, y: 0, width: 340, height: 480),
                styleMask: [.nonactivatingPanel, .borderless],
                backing: .buffered,
                defer: false
            )
            p.contentView = NSHostingView(rootView: DebugDrawerView(store: DebugTraceStore.shared) { [weak self] in self?.hide() })
            p.isOpaque = false
            p.backgroundColor = .clear
            p.hasShadow = true
            p.level = .floating
            p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .canJoinAllApplications]
            p.isMovableByWindowBackground = true
            p.hidesOnDeactivate = false
            p.appearance = NSAppearance(named: .darkAqua)
            if let s = NSScreen.screens.first?.visibleFrame {
                p.setFrameOrigin(NSPoint(x: s.maxX - 356, y: s.midY - 240))
            }
            panel = p
        }
        panel?.orderFrontRegardless()
    }

    func hide() {
        panel?.orderOut(nil)
    }
}
