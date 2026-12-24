import AppKit
import SwiftUI

@MainActor final class SettingsWindow {
    static let shared = SettingsWindow()
    private var window: NSWindow?

    func show() {
        if let w = window {
            w.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }
        let view = SettingsView(onClose: { [weak self] in self?.close() })
        let host = NSHostingView(rootView: view)
        let w = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 460, height: 390),
            styleMask: [.titled, .closable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        w.title = "FlashCUA Provider & Settings"
        w.titlebarAppearsTransparent = true
        w.isReleasedWhenClosed = false
        w.center()
        w.contentView = host
        window = w
        w.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func close() {
        window?.orderOut(nil)
    }
}

private struct ProviderPreset: Identifiable {
    let id: String
    let name: String
    let url: String
}

private let providerPresets: [ProviderPreset] = [
    .init(id: "omlx", name: "oMLX", url: "http://127.0.0.1:8000/v1"),
    .init(id: "lmstudio", name: "LM Studio", url: "http://127.0.0.1:1234/v1"),
    .init(id: "ollama", name: "Ollama", url: "http://127.0.0.1:11434/v1"),
    .init(id: "openrouter", name: "OpenRouter", url: "https://openrouter.ai/api/v1"),
    .init(id: "openai", name: "OpenAI", url: "https://api.openai.com/v1"),
]

struct SettingsView: View {
    var onClose: () -> Void

    @State private var baseURL: String = LocalBridge.shared.baseURL
    @State private var apiKey: String = LocalBridge.shared.apiKey
    @State private var selectedModel: String = LocalBridge.shared.selectedModel
    @State private var models: [String] = []
    @State private var testing: Bool = false
    @State private var statusMsg: String = ""
    @State private var statusOK: Bool = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("VLM Provider")
                .font(.system(size: 13, weight: .semibold))

            HStack(spacing: 6) {
                ForEach(providerPresets) { preset in
                    let active = baseURL.trimmingCharacters(in: CharacterSet(charactersIn: "/")) == preset.url
                    Button(preset.name) {
                        baseURL = preset.url
                        testConnection()
                    }
                    .buttonStyle(.bordered)
                    .tint(active ? Color(red: 1.0, green: 0.353, blue: 0.212) : .secondary)
                    .controlSize(.small)
                }
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("OpenAI-Compatible Base URL")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                TextField("http://127.0.0.1:8000/v1", text: $baseURL)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("API Key (optional for local servers)")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(.secondary)
                SecureField("Leave blank for oMLX / Ollama / LM Studio", text: $apiKey)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Model ID (blank = auto-detect)")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Button(testing ? "Testing…" : "Test & Fetch Models") {
                        testConnection()
                    }
                    .controlSize(.small)
                    .disabled(testing)
                }
                TextField("Auto-detect first VLM", text: $selectedModel)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))

                if !models.isEmpty {
                    Picker("Available Models", selection: $selectedModel) {
                        Text("Auto-detect VLM").tag("")
                        ForEach(models, id: \.self) { m in
                            Text(m).tag(m)
                        }
                    }
                    .labelsHidden()
                    .controlSize(.small)
                }
            }

            if !statusMsg.isEmpty {
                HStack(spacing: 6) {
                    Image(systemName: statusOK ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(statusOK ? .green : .orange)
                    Text(statusMsg)
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }
            }

            Spacer()

            HStack {
                Button("Cancel") { onClose() }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                Button("Save & Restart Server") {
                    LocalBridge.shared.applyProviderSettings(
                        baseURL: baseURL.trimmingCharacters(in: .whitespacesAndNewlines),
                        apiKey: apiKey.trimmingCharacters(in: .whitespacesAndNewlines),
                        model: selectedModel.trimmingCharacters(in: .whitespacesAndNewlines)
                    )
                    onClose()
                }
                .buttonStyle(.borderedProminent)
                .tint(Color(red: 1.0, green: 0.353, blue: 0.212))
                .keyboardShortcut(.defaultAction)
            }
        }
        .padding(18)
        .frame(width: 460, height: 390)
        .onAppear { testConnection() }
    }

    private func testConnection() {
        let trimmed = baseURL.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard let url = URL(string: "\(trimmed)/models") else {
            statusOK = false
            statusMsg = "Invalid URL"
            return
        }
        testing = true
        statusMsg = ""
        var req = URLRequest(url: url, timeoutInterval: 5)
        let key = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        if !key.isEmpty {
            req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        Task {
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                guard code >= 200 && code < 300 else {
                    await MainActor.run {
                        testing = false
                        statusOK = false
                        statusMsg = "HTTP \(code) from \(trimmed)/models"
                    }
                    return
                }
                let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
                let list = obj?["data"] as? [[String: Any]] ?? []
                let skip = ["assistant", "dflash", "draft", "embed", "rerank", "markitdown", "whisper"]
                let vlms = list.compactMap { m -> String? in
                    guard let id = m["id"] as? String else { return nil }
                    if let t = m["model_type"] as? String { return t == "vlm" ? id : nil }
                    return skip.contains(where: { id.lowercased().contains($0) }) ? nil : id
                }
                await MainActor.run {
                    models = vlms
                    testing = false
                    statusOK = true
                    statusMsg = vlms.isEmpty ? "Connected, but no VLM models listed." : "Connected — found \(vlms.count) model\(vlms.count == 1 ? "" : "s")."
                }
            } catch {
                await MainActor.run {
                    testing = false
                    statusOK = false
                    statusMsg = error.localizedDescription
                }
            }
        }
    }
}
