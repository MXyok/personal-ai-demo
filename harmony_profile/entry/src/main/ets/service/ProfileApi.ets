import { http } from '@kit.NetworkKit';
import { ProfileDetail, ProfileOverview } from '../model/ProfileModels';
import { API_BASE } from '../config/AppConfig';

export class ProfileApi {
  private static async getJson(path: string): Promise<string> {
    const request = http.createHttp();
    try {
      const response = await request.request(`${API_BASE}${path}`, {
        method: http.RequestMethod.GET,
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
    const body: string = await ProfileApi.getJson(`/api/profile/overview${query}`);
    return JSON.parse(body) as ProfileOverview;
  }

  static async detail(versionId: string): Promise<ProfileDetail> {
    const body: string = await ProfileApi.getJson(`/api/profile/assertions/${encodeURIComponent(versionId)}`);
    return JSON.parse(body) as ProfileDetail;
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
