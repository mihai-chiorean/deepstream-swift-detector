// Client for an OpenAI-compatible /v1/chat/completions server (llama.cpp with
// a vision-language model) that describes JPEG crops.
//
// Dormant: the only caller, TrackFinalizer, uses describeDisabled(trackId:)
// because crop extraction from NVMM surfaces is not implemented, and no such
// server is part of the compose stack.

import AsyncHTTPClient
import NIOCore
import Logging

#if canImport(FoundationEssentials)
    internal import FoundationEssentials
#else
    internal import Foundation
#endif

// MARK: - VLMClient

/// The actor protects its own state only. It is reentrant across the HTTP
/// await, so concurrent `describe` calls reach the server concurrently.
actor VLMClient {

    let baseURL: String
    private let httpClient: HTTPClient
    private let logger: Logger
    private var isAvailable: Bool = false

    /// The newest `maxDescriptions` results, served by the HTTP API.
    private var recentDescriptions: [VLMDescription] = []
    private let maxDescriptions = 50

    init(baseURL: String = "http://127.0.0.1:8090") {
        self.baseURL = baseURL
        self.httpClient = HTTPClient(eventLoopGroupProvider: .singleton)
        self.logger = Logger(label: "VLMClient")
    }

    deinit {
        try? httpClient.syncShutdown()
    }

    /// The model's description, or nil on any request or decode failure.
    func describe(
        jpegData: [UInt8],
        prompt: String,
        trackId: Int,
        label: String
    ) async -> String? {
        let b64 = Data(jpegData).base64EncodedString()

        let requestBody = ChatCompletionRequest(
            messages: [
                ChatMessage(role: "user", content: [
                    ContentPart(type: "image_url", text: nil,
                                imageURL: ImageURL(url: "data:image/jpeg;base64,\(b64)")),
                    ContentPart(type: "text", text: prompt, imageURL: nil),
                ])
            ],
            maxTokens: 256,
            temperature: 0.1
        )

        do {
            let bodyData = try JSONEncoder().encode(requestBody)

            var request = HTTPClientRequest(url: "\(baseURL)/v1/chat/completions")
            request.method = .POST
            request.headers.add(name: "Content-Type", value: "application/json")
            request.body = .bytes(ByteBuffer(bytes: bodyData))

            let response = try await httpClient.execute(request, timeout: .seconds(60))
            let responseBody = try await response.body.collect(upTo: 1024 * 1024)  // 1 MB max
            let responseData = Data(responseBody.readableBytesView)

            let completion = try JSONDecoder().decode(
                ChatCompletionResponse.self,
                from: responseData
            )

            guard let text = completion.choices.first?.message.content else {
                return nil
            }

            isAvailable = true

            let description = VLMDescription(
                trackId: trackId,
                label: label,
                description: text,
                timestamp: Date()
            )
            recentDescriptions.append(description)
            if recentDescriptions.count > maxDescriptions {
                recentDescriptions.removeFirst()
            }

            logger.info("VLM described track", metadata: [
                "trackId": "\(trackId)",
                "label": "\(label)",
                "description": "\(text.prefix(100))",
            ])

            return text

        } catch {
            logger.warning("VLM request failed: \(error)")
            isAvailable = false
            return nil
        }
    }

    /// Stand-in while crops are unavailable: sends nothing, returns nil.
    func describeDisabled(trackId: Int) async -> String? {
        logger.debug("VLM temporarily disabled — skipping crop for track \(trackId)")
        return nil
    }

    func checkHealth() async -> Bool {
        do {
            var request = HTTPClientRequest(url: "\(baseURL)/health")
            request.method = .GET
            let response = try await httpClient.execute(request, timeout: .seconds(5))
            isAvailable = response.status == .ok
        } catch {
            isAvailable = false
        }
        return isAvailable
    }

    var available: Bool { isAvailable }

    func getRecentDescriptions() -> [VLMDescription] {
        recentDescriptions
    }
}

// MARK: - VLM Description storage

struct VLMDescription: Codable, Sendable {
    let trackId: Int
    let label: String
    let description: String
    let timestamp: Date
}

// MARK: - OpenAI-compatible request/response types

private struct ChatCompletionRequest: Encodable {
    let model: String = "qwen3-vl"
    let messages: [ChatMessage]
    let maxTokens: Int
    let temperature: Float

    enum CodingKeys: String, CodingKey {
        case model, messages
        case maxTokens = "max_tokens"
        case temperature
    }
}

private struct ChatMessage: Encodable {
    let role: String
    let content: [ContentPart]
}

private struct ContentPart: Encodable {
    let type: String
    let text: String?
    let imageURL: ImageURL?

    enum CodingKeys: String, CodingKey {
        case type, text
        case imageURL = "image_url"
    }
}

private struct ImageURL: Encodable {
    let url: String
}

private struct ChatCompletionResponse: Decodable {
    let choices: [Choice]

    struct Choice: Decodable {
        let message: Message
    }

    struct Message: Decodable {
        let content: String?
    }
}
