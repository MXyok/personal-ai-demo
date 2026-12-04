import { http } from '@kit.NetworkKit';
import {
  ProactiveSuggestion,
  ProfileDetail,
  ProfileOverview,
  SuggestionFeedbackBody,
  SuggestionFeedbackResponse,
  SuggestionsResponse
} from '../model/ProfileModels';
import { API_BASE } from '../config/AppConfig';

export class ProfileApi {
  private static async requestJson(path: string, body?: SuggestionFeedbackBody): Promise<string> {
    const request = http.createHttp();
    try {
      const response = await request.request(`${API_BASE}${path}`, {
        method: body ? http.RequestMethod.POST : http.RequestMethod.GET,
        extraData: body ? JSON.stringify(body) : undefined,
        header: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        connectTimeout: 12000,
        readTimeout: 30000,
        usingCache: false
      });
      if (response.responseCode !== 200) {
        throw new Error(`HTTP ${response.responseCode}`);
      }
      if (typeof response.result === 'string') {
        return response.result as string;
      }
      return JSON.stringify(response.result);
    } finally {
      request.destroy();
    }
  }

  static async overview(preset: string): Promise<ProfileOverview> {
    const query: string = `?preset=${encodeURIComponent(preset)}&auto=0`;
    const body: string = await ProfileApi.requestJson(`/api/profile/overview${query}`);
    return JSON.parse(body) as ProfileOverview;
  }

  static async detail(versionId: string): Promise<ProfileDetail> {
    const body: string = await ProfileApi.requestJson(`/api/profile/assertions/${encodeURIComponent(versionId)}`);
    return JSON.parse(body) as ProfileDetail;
  }

  static async suggestions(): Promise<ProactiveSuggestion[]> {
    const body: string = await ProfileApi.requestJson('/api/mobile/proactive/suggestions?limit=1');
    return (JSON.parse(body) as SuggestionsResponse).suggestions;
  }

  static async suggestionFeedback(id: string, action: string, reason: string): Promise<ProactiveSuggestion> {
    const feedback: SuggestionFeedbackBody = { action: action, reason: reason };
    const path: string = `/api/mobile/proactive/suggestions/${encodeURIComponent(id)}/feedback`;
    const body: string = await ProfileApi.requestJson(path, feedback);
    return (JSON.parse(body) as SuggestionFeedbackResponse).suggestion;
  }

  static assetUrl(path: string | undefined): string {
    if (!path) {
      return '';
    }
    if (path.startsWith('http://') || path.startsWith('https://')) {
      return path;
    }
    return `${API_BASE}${path}`;
  }
}
